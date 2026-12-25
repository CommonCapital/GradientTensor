"""Run the same prompts through a frozen base and one or more LoRA adapters trained on it.

This module is the inference worker. It runs in an offline subprocess on the studio host or
inside a private Kaggle notebook, and never inside the API process.
"""
import json
import sys
import time
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator

from .core import TEXT, Strict, Turn, alternating, chat
from .rewards import Reward, parse, score

ID = '^[a-f0-9]{32}$'


class Decoding(Strict):
    mode: Literal['greedy','sample'] = 'greedy'
    temperature: float = Field(default=.7,gt=.05,le=2)
    top_p: float = Field(default=.95,gt=0,le=1)
    seed: int = Field(default=0,ge=0,le=2147483647)


class Item(Strict):
    text: str = Field(min_length=1,max_length=TEXT)
    reference: str | None = Field(default=None,max_length=TEXT)
    history: list[Turn] = Field(default=[],max_length=100)

    @field_validator('history')
    @classmethod
    def ordered(cls,value):
        return alternating(value)

    @field_validator('reference')
    @classmethod
    def blank(cls,value):
        return value or None


class Request(Strict):
    adapters: list[str] = Field(min_length=1,max_length=3)
    items: list[Item] = Field(min_length=1,max_length=20)
    tokens: int = Field(default=24,ge=1,le=256)
    decoding: Decoding = Decoding()
    consent: bool = False

    @field_validator('adapters')
    @classmethod
    def distinct(cls,ids):
        import re
        if len(set(ids))!=len(ids) or not all(re.fullmatch(ID[1:-1],i) for i in ids):
            raise ValueError('Select distinct saved adapters')
        return ids


def verify(folder,expected):
    from .checkpoints import file_hash
    if not expected:
        raise ValueError('No file hashes recorded')
    for name,checksum in expected.items():
        path=folder/name
        if (not name or Path(name).name!=name or path.is_symlink()
            or not path.is_file() or file_hash(path)!=checksum):
            raise ValueError('Missing or changed model file: '+name)


def check_history(items,model):
    if not chat(model) and any(item.history for item in items):
        raise ValueError('Prompts with earlier messages need an adapter for a chat model, such as Qwen2.5')


def check_references(items,reward):
    if not reward:
        return
    for i,item in enumerate(items,1):
        if item.reference is not None:
            try:
                parse(item.reference,reward.template)
            except ValueError as exc:
                raise ValueError(f'Reference {i} is not valid for {reward.template}: {exc}') from exc


def compare(base,adapters,request):
    """base: dict(folder, model, method, objective, hashes). adapters: list of dict(id, folder, hashes).

    Every column sees identical token IDs, context limit and decoding settings. With sampling, each
    prompt reseeds the generator to the same value before every column.
    """
    import torch
    from peft import PeftModel
    from .evaluation import matcher
    from .models import render,saved

    reward=Reward(**base['reward']) if base.get('reward') else None
    check_references(request.items,reward)
    correct=matcher(reward)
    check_history(request.items,base['model'])
    verify(base['folder']/'base',base['hashes'])
    for a in adapters:
        verify(a['folder'],a['hashes'])
    quant=base['method']=='qlora'
    model,tok=saved(base['folder'],base['model'],quant)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if not quant:
        model.to(device)
    model.eval()
    limit=min(512,model.config.max_position_embeddings)
    encoded=[]
    for i,item in enumerate(request.items,1):
        ids=tok.encode(render(tok,base['model'],base['objective'],item.text,item.history),add_special_tokens=False)
        if not ids or len(ids)+request.tokens>limit:
            raise ValueError(f'Prompt {i} and generation exceed the {limit}-token context. '
                             'Shorten the prompt or reduce tokens.')
        encoded.append(ids)
    d=request.decoding
    options=dict(do_sample=False) if d.mode=='greedy' else dict(
        do_sample=True,temperature=d.temperature,top_p=d.top_p,top_k=0)

    @torch.inference_mode()
    def generate(net):
        out=[]
        for i,ids in enumerate(encoded):
            if d.mode=='sample':
                torch.manual_seed(d.seed+i)
            inputs=torch.tensor([ids],device=device)
            start=time.perf_counter()
            output=net.generate(inputs,attention_mask=torch.ones_like(inputs),max_new_tokens=request.tokens,
                pad_token_id=tok.eos_token_id,eos_token_id=tok.eos_token_id,**options)
            if device=='cuda':
                torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            response=output[0,len(ids):].tolist()
            text=tok.decode(response,skip_special_tokens=True)
            sample=dict(text=text,tokens=len(response),seconds=seconds)
            ref=request.items[i].reference
            if ref is not None:
                sample['exact']=correct(text,ref)
                if reward:
                    sample['reward']=score(reward,ref,text)['total']
            out.append(sample)
        return out

    columns=[dict(id='base',label='Base model')]
    outputs={'base':generate(model)}
    tuned=None
    for a in adapters:
        if tuned is None:
            tuned=PeftModel.from_pretrained(model,a['folder'],adapter_name=a['id'],is_trainable=False)
        else:
            tuned.load_adapter(a['folder'],adapter_name=a['id'],is_trainable=False)
        tuned.set_adapter(a['id'])
        tuned.eval()
        columns.append(dict(id=a['id'],label=a.get('label') or a['id'][:8]))
        outputs[a['id']]=generate(tuned)
    items=[dict(text=item.text,reference=item.reference,history=[t.model_dump() for t in item.history],outputs={c['id']:outputs[c['id']][i] for c in columns})
           for i,item in enumerate(request.items)]
    return dict(device=device,tokens=request.tokens,decoding=d.model_dump(),
                objective=base['objective'],model=base['model'],method=base['method'],
                reward=reward.model_dump() if reward else None,
                columns=columns,items=items,summary=summarize(columns,items))


def summarize(columns,items):
    summary={}
    for c in columns:
        samples=[i['outputs'][c['id']] for i in items]
        scored=[s for s in samples if 'exact' in s]
        rewarded=[s['reward'] for s in samples if 'reward' in s]
        summary[c['id']]=dict(
            scored=len(scored),exact=sum(s['exact'] for s in scored),
            reward=sum(rewarded)/len(rewarded) if rewarded else None,
            tokens=sum(s['tokens'] for s in samples)/len(samples),
            seconds=sum(s['seconds'] for s in samples)/len(samples))
    return summary


def from_run(folder,report,request):
    """Single run: the adapter and frozen base saved by one training job (local or Kaggle output)."""
    if folder.name!=report['job'] or not report['reload_verified']:
        raise ValueError('Select a verified run')
    base=dict(folder=folder,model=report['model'],method=report.get('method','lora'),
              objective=report.get('objective','sft'),hashes=report['base'],reward=report.get('reward'))
    return compare(base,[dict(id=report['job'],folder=folder/'adapter',hashes=report['adapter'],
                              label=report['job'][:8])],request)


if __name__=='__main__':
    data=json.load(sys.stdin)
    try:
        base=data['base']
        base['folder']=Path(base['folder'])
        adapters=[dict(a,folder=Path(a['folder'])) for a in data['adapters']]
        print(json.dumps(compare(base,adapters,Request(**data['request']))))
    except (ValueError,RuntimeError,ImportError,OSError) as exc:
        print(json.dumps(dict(error=str(exc)[:500])))
