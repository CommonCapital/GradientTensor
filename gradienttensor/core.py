from typing import Literal
from .hub import PIN
from .rewards import Reward, label_set, parse
from pydantic import model_serializer, model_validator
import hashlib
import json
import random
import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator


QWEN = 'qwen2.5-0.5b'
QWEN3 = 'qwen3-0.6b'
QWENS = (QWEN,QWEN3)
BUILTIN = ('distilgpt2','smollm2',*QWENS,'demo')  # Studio order; every entry can run on Kaggle.
QUANTIZABLE = ('smollm2',*QWENS)
# Tiny GPT-2 is accepted as a pipeline fixture for tests; the studio offers the others.
REINFORCE = ('distilgpt2',*QWENS,'demo')
# Layers LoRA can adapt, in model order, and the ones it adapts unless the job says otherwise.
GPT2_LAYERS = ('c_attn','attn.c_proj','mlp.c_fc','mlp.c_proj')
LLAMA_LAYERS = ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
# Hybrid Nemotron models have few attention layers, so the default includes their Mamba-2 layers (in_proj, out_proj).
NEMOTRON_LAYERS = ('q_proj','k_proj','v_proj','o_proj','in_proj','out_proj','up_proj','down_proj')


# Models imported from disk (local.py). The ID says what they can do, so a job can be checked without the files.
FAMILY = r'(?:llama|qwen2|qwen3|mistral|gemma3|nemotronh)(?:-chat)?'
IMPORTED = FAMILY+'-[a-f0-9]{64}'
# The same kinds of model at a fixed commit on Hugging Face (published.py). GPT-2 snapshots have no part after #.
HOSTED = PIN+'#'+FAMILY


def imported(model):
    return bool(re.fullmatch(IMPORTED,model))


def hosted(model):
    return bool(re.fullmatch(HOSTED,model))


def outside(model):
    """Models the user brought, from disk or from Hugging Face, other than GPT-2."""
    return imported(model) or hosted(model)


def family(model):
    """llama, qwen2, qwen3, mistral, gemma3 or nemotronh for models the user brought."""
    return model.split('#')[-1].split('-')[0]


def decoder(model):
    """Llama-style layers: SmolLM2, Qwen and models the user brought. Every other model is a GPT-2."""
    return model in QUANTIZABLE or outside(model)


def chat(model):
    """Models that receive prompts through a chat template and accept conversations."""
    return model in QWENS or (imported(model) and '-chat-' in model) or (hosted(model) and model.endswith('-chat'))


def thinks(model):
    """Models that write their reasoning first unless told not to. GradientTensor always turns that off, because
    training answers contain no reasoning and long reasoning would not fit the token limits."""
    return family(model) in ('qwen3','nemotronh') and chat(model)


def layers(model):
    """(available, default) LoRA target modules."""
    if family(model)=='nemotronh':
        return NEMOTRON_LAYERS,('q_proj','v_proj','in_proj','out_proj')
    if decoder(model):
        return LLAMA_LAYERS,('q_proj','v_proj')
    return GPT2_LAYERS,('c_attn',)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def split_indices(count):
    """Fixed split by position. Checkpoints depend on it: changing it breaks resume of existing runs."""
    order = list(range(count))
    random.Random(42).shuffle(order)
    n = count // 10
    return dict(test=order[:n], validation=order[n:2*n], train=order[2*n:])


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)


TEXT = 4096  # Characters per message. The model's token limit is checked separately.


class Turn(Strict):
    role: Literal['system','user','assistant']
    content: str = Field(min_length=1, max_length=TEXT)

    @field_validator('content')
    @classmethod
    def normalize(cls, value):
        return unicodedata.normalize('NFC', value)


def alternating(history):
    """Messages before the last user message: an optional system message, then complete exchanges."""
    body = history[1:] if history and history[0].role=='system' else history
    if len(body)%2 or any(t.role!=('user','assistant')[i%2] for i,t in enumerate(body)):
        raise ValueError('Messages must alternate between user and assistant, after an optional system message')
    return history


def transcript(history, prompt):
    """Readable text for people. Models see the chat template instead."""
    if not history:
        return prompt
    return '\n'.join([f'{t.role.capitalize()}: {t.content}' for t in history]+['User: '+prompt])


class Pair(Strict):
    """One example. history holds earlier messages of a conversation and is empty for single questions."""
    prompt: str = Field(min_length=1, max_length=TEXT)
    completion: str = Field(min_length=1, max_length=TEXT)
    history: list[Turn] = Field(default=[], max_length=100)

    @field_validator('prompt', 'completion')
    @classmethod
    def normalize(cls, value):
        return unicodedata.normalize('NFC', value)

    @field_validator('history')
    @classmethod
    def ordered(cls, value):
        return alternating(value)

    @model_serializer(mode='wrap')
    def compact(self, handler):
        """Single questions must serialize exactly as before conversations existed: see Spec.compact()."""
        data = handler(self)
        if not data.get('history',True):
            del data['history']
        return data

    def question(self):
        """Everything the model sees before its final answer, as a comparable value."""
        return tuple((t.role,t.content) for t in self.history),self.prompt


def unique_rows(rows, skip=False):
    """Drop exact duplicates. Different answers to one question are an error, or dropped with skip."""
    found = {}
    for row in rows:
        if found.setdefault(row.question(), row) != row and not skip:
            raise ValueError('Conflicting answers for the same prompt')
    if len(found) < 10:
        raise ValueError('Provide at least ten unique prompts')
    return list(found.values())


class Spec(Strict):
    method: Literal['lora','qlora'] = 'lora'
    objective: Literal['sft','grpo'] = 'sft'
    reward: Reward | None = None

    @model_validator(mode='after')
    def check_objective(self):
        if self.method=='qlora' and (not decoder(self.model) or self.objective!='sft'):
            raise ValueError('QLoRA requires SmolLM2, Qwen or an imported model other than GPT-2, and supervised fine-tuning')
        if self.precision=='fast' and self.method=='qlora':
            raise ValueError('QLoRA already computes in 16 bits. Use precision fast with LoRA')
        if self.precision=='fast' and family(self.model) in ('gemma3','nemotronh'):
            raise ValueError('Values in Gemma 3 and hybrid Nemotron models can exceed the 16-bit range. Use precision standard')
        if self.batching and (self.objective!='sft' or self.accumulation<2):
            raise ValueError('Batching computes the examples of one update together. It needs supervised fine-tuning and accumulation of 2 or more')
        if not chat(self.model) and any(r.history for r in self.rows):
            raise ValueError('Conversations need a chat model, such as Qwen2.5-0.5B Instruct.')
        if thinks(self.model) and any(tag in text for r in self.rows for text in [r.completion]+[t.content for t in r.history if t.role=='assistant']
                                      for tag in ('<think>','</think>')):
            raise ValueError('This model is trained with thinking turned off. Remove <think> blocks from the answers')
        if self.objective=='sft':
            if self.reward is not None:
                raise ValueError('Rewards require GRPO')
        else:
            if self.reward is None or not (self.model in REINFORCE or outside(self.model)):
                raise ValueError('GRPO requires DistilGPT2, Qwen or an imported model other than GPT-2, and a reward configuration')
            for i,row in enumerate(self.rows,1):
                try:
                    parse(row.completion,self.reward.template)
                except ValueError as exc:
                    raise ValueError(f'Reference {i}: {exc}') from exc
            if self.reward.template=='label-v1':
                self.reward=self.reward.model_copy(update=dict(labels=label_set(r.completion for r in self.rows)))
        return self

    model: str = Field(default='demo', pattern=r'^(demo|distilgpt2|smollm2|qwen2\.5-0\.5b|qwen3-0\.6b|[a-f0-9]{64}|'+IMPORTED+'|'+HOSTED+'|'+PIN+r')$')
    steps: int = Field(default=40, ge=1, le=1000)
    lr: float = Field(default=.003, gt=0, le=.05)
    rank: int = Field(default=4, ge=1, le=32)
    seed: int = Field(default=42, ge=0, le=2147483647)
    rows: list[Pair] = Field(min_length=10, max_length=5000)
    # Added after the first checkpoints were written: see compact().
    alpha: int | None = Field(default=None, ge=1, le=256)  # None means 2 * rank.
    dropout: float = Field(default=0., ge=0, le=.5)
    targets: list[str] | None = Field(default=None, min_length=1, max_length=8)  # None means the model's default.
    accumulation: int = Field(default=1, ge=1, le=16)
    precision: Literal['standard','fast'] = 'standard'  # fast: frozen base in FP16, NVIDIA GPUs only.
    batching: bool = False  # Compute the examples of one update together where they are short.

    @model_validator(mode='after')
    def canonical(self):
        """Equal settings get one spelling, so they also get one configuration hash."""
        if self.targets is not None:
            available,default=layers(self.model)
            unknown=[t for t in self.targets if t not in available]
            if unknown:
                raise ValueError(f'Unknown layers for this model: {", ".join(unknown)[:200]}. Choose from {", ".join(available)}')
            chosen=[t for t in available if t in self.targets]
            self.targets=None if tuple(chosen)==default else chosen
        if self.alpha==2*self.rank:
            self.alpha=None
        return self

    @model_serializer(mode='wrap')
    def compact(self, handler):
        """Leave later settings out while unused. Checkpoints and Kaggle runs store a hash of this output,
        so a job that does not use them must serialize exactly as it did before they existed."""
        data=handler(self)
        for name,unused in (('alpha',None),('dropout',0),('targets',None),('accumulation',1),('precision','standard'),('batching',False)):
            if name in data and data[name]==unused:
                del data[name]
        return data

    def lora(self):
        """The added settings with defaults filled in, as training applies them."""
        return dict(alpha=self.alpha or 2*self.rank,dropout=self.dropout,
                    targets=self.targets or list(layers(self.model)[1]),accumulation=self.accumulation)

    @field_validator('rows')
    @classmethod
    def unique(cls, rows):
        return unique_rows(rows)

    def split(self):
        return {k:[self.rows[i] for i in v] for k,v in split_indices(len(self.rows)).items()}


def fixture():
    return Spec(rows=[Pair(prompt=f'{i} is even?', completion='yes' if i%2 == 0 else 'no')
                      for i in range(100)])


def sentiment():
    rows = []
    for noun in ('book','film','play','concert','meal','game','show','album','story','song'):
        for word,label in [('wonderful','positive'),('excellent','positive'),('great','positive'),
                           ('amazing','positive'),('fantastic','positive'),('terrible','negative'),
                           ('awful','negative'),('horrible','negative'),('bad','negative'),('dreadful','negative')]:
            rows.append(Pair(prompt=f'Review: The {noun} was {word}.\nSentiment:',completion=label))
    return Spec(model='distilgpt2',rows=rows,rank=8,steps=150,lr=.0005)


def quiz():
    """Multiple choice with answers that can be checked by eye."""
    draw = random.Random(3)
    rows = []
    for i in range(80):
        numbers = draw.sample(range(10,1000),4)
        largest = i%2==0
        options = '\n'.join(f'{l}) {n}' for l,n in zip('ABCD',numbers))
        rows.append(Pair(prompt=f'Which number is the {"largest" if largest else "smallest"}?\n{options}\nAnswer with the letter only.',
                         completion='ABCD'[numbers.index((max if largest else min)(numbers))]))
    return rows


REASONING = 'Think step by step. Then end with one line in this form: Answer: <number>'


def stories():
    """Two-step word problems for rewards on the final answer."""
    draw = random.Random(4)
    rows = []
    for i in range(80):
        name = ('Ada','Ben','Cleo','Dan','Eve')[i%5]
        thing = ('apples','books','coins','pens')[i%4]
        boxes,each,change = draw.randint(3,9),draw.randint(4,12),draw.randint(2,11)
        more = i%2==0
        rows.append(Pair(prompt=f'{name} has {boxes} boxes with {each} {thing} in each. {name} then {"buys" if more else "gives away"} '
                                f'{change} {thing}. How many {thing} does {name} have now?\n\n{REASONING}',
                         completion=str(boxes*each+(change if more else -change))))
    return rows


def counting():
    rows = [Pair(prompt=f'{i}, {i+1}, {i+2},',completion=str(i+3)) for i in range(40)]
    return Spec(model='distilgpt2',steps=20,rank=8,lr=.0001,rows=rows,
                objective='grpo',reward=Reward(group=8,temperature=1.25))
