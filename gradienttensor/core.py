from typing import Literal
from .hub import PIN
from .rewards import Reward, parse
from pydantic import model_validator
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
