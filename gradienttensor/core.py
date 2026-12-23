from typing import Literal
from .hub import PIN
from .rewards import Reward, parse
from pydantic import model_serializer, model_validator
import hashlib
import json
import random
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator


QWEN = 'qwen2.5-0.5b'
BUILTIN = ('distilgpt2','smollm2',QWEN,'demo')  # Studio order; every entry can run on Kaggle.
QUANTIZABLE = ('smollm2',QWEN)
# Tiny GPT-2 is accepted as a pipeline fixture for tests; the studio offers the other two.
REINFORCE = ('distilgpt2',QWEN,'demo')
# Layers LoRA can adapt, in model order, and the ones it adapts unless the job says otherwise.
GPT2_LAYERS = ('c_attn','attn.c_proj','mlp.c_fc','mlp.c_proj')
LLAMA_LAYERS = ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')


def layers(model):
    """(available, default) LoRA target modules. Every model except SmolLM2 and Qwen2.5 is a GPT-2."""
    if model in QUANTIZABLE:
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


class Pair(Strict):
    prompt: str = Field(min_length=1, max_length=1024)
    completion: str = Field(min_length=1, max_length=1024)

    @field_validator('prompt', 'completion')
    @classmethod
    def normalize(cls, value):
        return unicodedata.normalize('NFC', value)


class Spec(Strict):
    method: Literal['lora','qlora'] = 'lora'
    objective: Literal['sft','grpo'] = 'sft'
    reward: Reward | None = None

    @model_validator(mode='after')
    def check_objective(self):
        if self.method=='qlora' and (self.model not in QUANTIZABLE or self.objective!='sft'):
            raise ValueError('QLoRA requires SmolLM2 or Qwen2.5 and supervised fine-tuning')
        if self.objective=='sft':
            if self.reward is not None:
                raise ValueError('Rewards require GRPO')
        else:
            if self.reward is None or self.model not in REINFORCE:
                raise ValueError('GRPO requires DistilGPT2 or Qwen2.5 and a reward configuration')
            for i,row in enumerate(self.rows,1):
                try:
                    parse(row.completion,self.reward.template)
                except ValueError as exc:
                    raise ValueError(f'Reference {i}: {exc}') from exc
        return self

    model: str = Field(default='demo', pattern=r'^(demo|distilgpt2|smollm2|qwen2\.5-0\.5b|[a-f0-9]{64}|'+PIN+r')$')
    steps: int = Field(default=40, ge=1, le=1000)
    lr: float = Field(default=.003, gt=0, le=.05)
    rank: int = Field(default=4, ge=1, le=32)
    seed: int = Field(default=42, ge=0, le=2147483647)
    rows: list[Pair] = Field(min_length=10, max_length=5000)
    # Added after the first checkpoints were written: see compact().
    alpha: int | None = Field(default=None, ge=1, le=256)  # None means 2 * rank.
    dropout: float = Field(default=0., ge=0, le=.5)
    targets: list[str] | None = Field(default=None, min_length=1, max_length=7)  # None means the model's default.
    accumulation: int = Field(default=1, ge=1, le=16)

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
        for name,unused in (('alpha',None),('dropout',0),('targets',None),('accumulation',1)):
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
        pairs = {}
        for row in rows:
            if pairs.setdefault(row.prompt, row) != row:
                raise ValueError('Conflicting answers for the same prompt')
        if len(pairs) < 10:
            raise ValueError('Provide at least ten unique prompts')
        return list(pairs.values())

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


def counting():
    rows = [Pair(prompt=f'{i}, {i+1}, {i+2},',completion=str(i+3)) for i in range(40)]
    return Spec(model='distilgpt2',steps=20,rank=8,lr=.0001,rows=rows,
                objective='grpo',reward=Reward(group=8,temperature=1.25))
