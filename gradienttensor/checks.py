"""Dataset checks: near-duplicate prompts, train/test leakage and token lengths.

Nothing here changes the split. Near-duplicates are found with IDF-weighted word overlap, so wording that
every prompt shares (a template) does not make two prompts similar. Prompts whose numbers or operators
differ are treated as different questions. Paraphrases with different words are not detected.
"""
import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median

from pydantic import Field

from . import store
from .core import Pair, Spec, Strict, split_indices, transcript, unique_rows
from .evaluation import answer_limit
from .models import PINS, qwen_text
from . import local
from .core import QWENS, chat, hosted, outside

SIMILAR = .75              # Weighted Jaccard overlap at which two prompts count as near-duplicates.
WORK = 100_000_000         # Token comparisons before the search stops and reports a partial result.
TOKENIZER_BYTES = 20_000_000

# Scripts written without spaces are compared per character.
WORD = re.compile(r'[\u3040-\u30ff\u3400-\u9fff]|[^\W\d_\u3040-\u30ff\u3400-\u9fff]+')
EXACT = re.compile(r'[0-9]+(?:[.,][0-9]+)*|[+*=<>^%×÷−]|(?<![^\W\d_])[-/](?![^\W\d_])')


class Check(Strict):
    rows: list[Pair] = Field(min_length=10,max_length=5000)
    model: str = Field(default='demo',max_length=256)
    objective: str = Field(default='sft',pattern='^(sft|grpo)$')
    tokens: int | None = Field(default=None,ge=1,le=256)
    final: bool = False  # Scored on the final number, so long worked references are fine.


class Rows(Strict):
    rows: list[Pair] = Field(min_length=10,max_length=5000)


class Tokenizer(Strict):
    model: str = Field(max_length=256)


def plain(text):
    """Case, spacing and sentence punctuation do not make a prompt different."""
    text=unicodedata.normalize('NFKC',text).casefold()
    return ' '.join(re.sub(r'[!?;:"\'“”‘’…]|[.,](?![0-9])',' ',text).split())


@lru_cache(maxsize=4)
def similar(prompts):
    """Pairs (i,j), i<j, of near-duplicate prompts, and whether the search was cut short."""
    texts=[plain(p) for p in prompts]
    words=[frozenset(WORD.findall(t)) for t in texts]
    found=Counter(w for s in words for w in s)
    weight={w:math.log(len(texts)/n) for w,n in found.items()}
    total=[sum(weight[w] for w in s) for s in words]
    exact=[tuple(EXACT.findall(t)) for t in texts]
    pairs=set()
    same=defaultdict(list)
    seen=defaultdict(list)
    work=0
    for i,text in enumerate(texts):
        pairs.update((j,i) for j in same[text])
        same[text].append(i)
        if not total[i]:
            continue
        # Two prompts this similar must share one of their rarest words, so only those are looked up.
        rest=total[i]
        candidates=set()
        for w in sorted(words[i],key=lambda w:(found[w],w)):
            if rest<SIMILAR*total[i]-1e-9 or not weight[w]:
                break
            bucket=seen[exact[i],w]
            candidates.update(bucket)
            bucket.append(i)
            rest-=weight[w]
        for j in candidates:
            if work>WORK:
                return frozenset(pairs),True
            small,large=sorted((total[i],total[j]))
            if small<SIMILAR*large-1e-9:
                continue
            work+=min(len(words[i]),len(words[j]))
            shared=sum(weight[w] for w in words[i]&words[j])
            if shared>=SIMILAR*(total[i]+total[j]-shared)-1e-9:
                pairs.add((j,i))
    return frozenset(pairs),False


def neighbours(rows):
    pairs,partial=similar(tuple('\n'.join([*(t.content for t in r.history),r.prompt]) for r in rows))
    near=defaultdict(set)
    for i,j in pairs:
        near[i].add(j)
        near[j].add(i)
    return near,partial


def distinct(rows):
    """Keep the first of each group of near-duplicates until none remain. Then no split can leak them."""
    while True:
        near,partial=neighbours(rows)
        kept=set()
        for i in range(len(rows)):
            if not near[i]&kept:
                kept.add(i)
        if len(kept)==len(rows):
            return rows,partial
        rows=[r for i,r in enumerate(rows) if i in kept]


def overlap(rows):
    """Near-duplicates in the dataset and held-out prompts that closely match a training prompt."""
    near,partial=neighbours(rows)
    parts=split_indices(len(rows))
    where={i:k for k,v in parts.items() for i in v}
    leaked={k:[i for i in parts[k] if any(where[j]=='train' for j in near[i])] for k in ('validation','test')}
    pairs=[(i,min(j for j in near[i] if where[j]=='train')) for k in ('test','validation') for i in leaked[k]]
    listed={tuple(sorted(p)) for p in pairs}
    every=sorted({(i,j) for i in near for j in near[i] if i<j})
    pairs+=[p for p in every if p not in listed]
    kept,cut=distinct(rows)
    return dict(similar=len(rows)-len(kept),remaining=len(kept),partial=partial or cut,
        leaks={k:len(v) for k,v in leaked.items()},
        conflicts=sum(plain(rows[i].completion)!=plain(rows[j].completion) for i,j in every),
        examples=[dict(first=dict(rows[i].model_dump(),split=where[i]),second=dict(rows[j].model_dump(),split=where[j]))
                  for i,j in pairs[:5]])


def lengths(prompts,answers,limit,rollout=None,final=False):
    """prompts/answers: token counts per example in dataset order, without EOS.

    A GRPO rollout may be longer than the reference. Supervised runs generate answers only for held-out
    examples, while GRPO generates them for every example.
    """
    parts=split_indices(len(answers))
    held=set(range(len(answers))) if rollout else {*parts['validation'],*parts['test']}
    need=[p+max(a+1,rollout or 0) for p,a in zip(prompts,answers,strict=True)]
    longest=max(need)
    width=max(1,math.ceil(longest/12))
    bins=[0]*math.ceil(longest/width)
    for n in need:
        bins[(n-1)//width]+=1
    budget=answer_limit([answers[i] for i in held],rollout)
    return dict(limit=limit,longest=longest,median=float(median(need)),width=width,bins=bins,budget=budget,
                over=[i for i,n in enumerate(need) if n>limit],unreachable=[i for i,a in enumerate(answers) if i in held and a>budget and not final])


def recorded(rows,data,limit,rollout=None,final=False):
    """Counts saved in the run report. No prompts or answers, so they can appear in a model card."""
    near=overlap(rows)
    parts=split_indices(len(rows))
    encoded={i:x for k,v in parts.items() for i,x in zip(v,data[k],strict=True)}
    order=[encoded[i] for i in range(len(rows))]
    size=lengths([n for _,_,n in order],[len(ids)-n-1 for ids,_,n in order],limit,rollout,final)
    late=set(size['unreachable'])
    return dict(similar=near['similar'],leaks=near['leaks'],partial=near['partial'],
        longest=size['longest'],median=size['median'],limit=limit,budget=size['budget'],
        unreachable={k:len(late.intersection(parts[k])) for k in ('validation','test')})


def pinned(model):
    if model in PINS:
        return PINS[model]
    if model.startswith('hf:') and not hosted(model):
        repo,revision=model[3:].split('@')
        return repo,revision
    return None


def tokenizer_file(model):
    """tokenizer.json already on this computer, or None. Never uses the network."""
    pin=pinned(model)
    if not pin:
        return local.folder(model)/'tokenizer.json'
    repo,revision=pin
    cache=os.getenv('HF_HUB_CACHE') or Path(os.getenv('HF_HOME') or Path.home()/'.cache'/'huggingface')/'hub'
    for path in (store.ROOT/'tokenizers'/f'{revision}.json',
                 Path(cache)/('models--'+repo.replace('/','--'))/'snapshots'/revision/'tokenizer.json'):
        if path.is_file():
            return path
    return None


@lru_cache(maxsize=2)
def tokenizer(path):
    from tokenizers import Tokenizer as Reader
    return Reader.from_file(path)


def fetch(model):
    """Download only tokenizer.json for a pinned public model, after the user asks for it."""
    from urllib.request import urlopen
    from tokenizers import Tokenizer as Reader
    model=Spec.model_validate(dict(model=model,rows=[dict(prompt=str(i),completion='0') for i in range(10)])).model
    if hosted(model):
        # Its chat format and settings are needed as well, and must match what the ID promises.
        from . import published
        found=published.request(*published.parts(model))['id']
        if found!=model:
            raise ValueError(f'The model does not match its ID. Use {found}')
        return
    pin=pinned(model)
    if not pin:
        raise ValueError('This model has no public tokenizer to download')
    repo,revision=pin
    with urlopen(f'https://huggingface.co/{repo}/resolve/{revision}/tokenizer.json',timeout=60) as response:
        raw=response.read(TOKENIZER_BYTES+1)
    if len(raw)>TOKENIZER_BYTES:
        raise ValueError('Tokenizer file is too large')
    try:
        Reader.from_str(raw.decode())
    except Exception as exc:
        raise ValueError('The downloaded tokenizer could not be read') from exc
    folder=store.ROOT/'tokenizers'
    folder.mkdir(parents=True,exist_ok=True)
    part=folder/f'{revision}.{os.getpid()}.part'
    part.write_bytes(raw)
    part.replace(folder/f'{revision}.json')


def measure(check):
    """Token lengths as the training worker will see them, or why they are unavailable."""
    if not chat(check.model) and any(r.history for r in check.rows):
        return dict(status='chat')
    if check.model=='demo':
        # The fixture tokenizer has one token per UTF-8 byte.
        count=lambda texts:[len(t.encode()) for t in texts]
        limit=128
    else:
        path=tokenizer_file(check.model)
        if path is None or not path.is_file():
            return dict(status='download')
        try:
            reader=tokenizer(str(path))
        except ImportError:
            return dict(status='library')
        count=lambda texts:[len(e.ids) for e in reader.encode_batch(texts,add_special_tokens=False)]
        limit=512
        if not pinned(check.model):
            config=json.loads((path.parent/'config.json').read_text())
            limit=min(limit,config.get('n_positions') or config['max_position_embeddings'])
    if check.model in QWENS:
        texts=[qwen_text(r.prompt,r.history,check.model) for r in check.rows]
    elif outside(check.model):
        try:
            texts=local.token_texts(check.model,check.rows,check.objective)
        except ImportError:
            return dict(status='library')
    else:
        texts=[r.prompt+('' if check.objective=='grpo' else '\n') for r in check.rows]
    answers=[r.completion for r in check.rows]
    counted=count(answers)
    if outside(check.model) and chat(check.model):
        line=reader.encode('\n',add_special_tokens=False).ids
        added=set(reader.get_added_tokens_decoder())
        inside=[local.continues(line,(e.ids or [None])[-1],added) for e in reader.encode_batch(texts,add_special_tokens=False)]
        if any(inside):
            joined=count(['\n'+a for a in answers])
            counted=[j-len(line) if i else c for i,j,c in zip(inside,joined,counted)]
    size=lengths(count(texts),counted,
                 limit,check.tokens if check.objective=='grpo' else None,check.final and check.objective=='grpo')
    return dict(size,status='ready',over=len(size['over']),unreachable=len(size['unreachable']),
                too_long=[transcript(check.rows[i].history,check.rows[i].prompt)[:300] for i in size['over'][:3]])


def run(check):
    rows=unique_rows(check.rows)
    return dict(overlap(rows),total=len(rows),tokens=measure(check.model_copy(update=dict(rows=rows))))
