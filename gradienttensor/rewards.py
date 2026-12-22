"""Bounded, non-executable verifiers shared by the studio and trainer."""
import json
import math
import re
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Reward(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    template: Literal['math-v1','json-v1'] = 'math-v1'
    correctness: float = Field(default=1.,gt=0,le=10)
    format: float = Field(default=.2,ge=0,le=10)
    group: int = Field(default=4,ge=2,le=8)
    tokens: int = Field(default=1,ge=1,le=32)
    temperature: float = Field(default=1.,gt=.05,le=2)

    @model_validator(mode='after')
    def check_budget(self):
        if self.template=='json-v1' and self.tokens<4:
            raise ValueError('Choose at least four generation tokens for JSON')
        return self


def unique(items):
    if len(dict(items))!=len(items):
        raise ValueError('Duplicate key')
    return dict(items)


def parse(text, template):
    text=text.strip()
    if template=='math-v1':
        if not re.fullmatch(r'[+-]?[0-9]{1,32}(?:\.[0-9]{1,16})?',text):
            raise ValueError('Expected a single decimal number')
        return Decimal(text)
    try:
        data=json.loads(text,object_pairs_hook=unique)
    except (RecursionError,ValueError):
        raise ValueError('Expected a flat JSON object') from None
    if not isinstance(data,dict) or not data or any(
        isinstance(v,(list,dict)) or (isinstance(v,float) and not math.isfinite(v))
        for v in data.values()):
        raise ValueError('Expected a nonempty flat JSON object with scalar values')
    return data


def score(config, reference, candidate):
    expected=parse(reference,config.template)
    try:
        actual=parse(candidate,config.template)
    except ValueError:
        return dict(correctness=0.,format=0.,total=0.)
    if config.template=='json-v1':
        valid=actual.keys()==expected.keys() and all(type(actual[k]) is type(v) for k,v in expected.items())
        correct=sum(actual[k]==v for k,v in expected.items())/len(expected) if valid else 0.
    else:
        valid=True
        correct=float(actual==expected)
    total=(config.correctness*correct+config.format*valid)/(config.correctness+config.format)
    return dict(correctness=correct,format=float(valid),total=total)


class Preview(BaseModel):
    reward: Reward
    reference: str = Field(min_length=1,max_length=1024)
    candidate: str = Field(max_length=2048)
