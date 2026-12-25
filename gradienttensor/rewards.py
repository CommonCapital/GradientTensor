"""Bounded, non-executable verifiers shared by the studio and trainer."""
import json
import math
import re
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

TEMPLATES = ('math-v1','json-v1','label-v1','choice-v1','answer-v1')
LABELS = 50

class Reward(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    template: Literal[TEMPLATES] = 'math-v1'
    correctness: float = Field(default=1.,gt=0,le=10)
    format: float = Field(default=.2,ge=0,le=10)
    group: int = Field(default=4,ge=2,le=8)
    tokens: int = Field(default=1,ge=1,le=256)
    temperature: float = Field(default=1.,gt=.05,le=2)
    # label-v1 only: every answer in the dataset. Spec fills it in, so saved runs keep their own scorer.
    labels: list[str] | None = Field(default=None,min_length=2,max_length=LABELS)

    @model_validator(mode='after')
    def check_budget(self):
        if self.template=='json-v1' and self.tokens<4:
            raise ValueError('Choose at least four generation tokens for JSON')
        if self.template=='answer-v1' and self.tokens<16:
            raise ValueError('Choose at least 16 generation tokens so there is room to reason')
        if self.template!='label-v1':
            self.labels=None
        return self

    @model_serializer(mode='wrap')
    def compact(self,handler):
        """Older jobs must serialize exactly as before labels existed: see Spec.compact()."""
        data=handler(self)
        if data.get('labels',0) is None:
            del data['labels']
        return data


def unique(items):
    if len(dict(items))!=len(items):
        raise ValueError('Duplicate key')
    return dict(items)


NUMBER = r'[+-]?(?:[0-9]{1,3}(?:,[0-9]{3}){1,10}|[0-9]{1,32})(?:\.[0-9]{1,16})?'
# A minus sign after a digit, letter or bracket is a subtraction, not a negative number.
ANY_NUMBER = re.compile(r'(?<![\w.,)\]])'+NUMBER+r'|(?<=[-+$])(?:[0-9]{1,3}(?:,[0-9]{3}){1,10}|[0-9]{1,32})(?:\.[0-9]{1,16})?')
MARKER = re.compile(r'^[ \t]*(?:Answer:|####)',re.M)
FINAL = re.compile(r'[ \t]*(?:Answer:|####)[ \t]*('+NUMBER+r')[ \t]*')
# "B", "(B)", "B." or "B) Paris"
CHOICE = re.compile(r'\(?([A-Za-z])(?:\)|[.:]|\)[.:])?(?:(?<=[).:])[ \t]+\S[^\n]*)?')


def number(text):
    return Decimal(text.replace(',',''))


def final_line(text):
    """The number on a last line such as "Answer: 42" or "#### 42", if that is the only such line."""
    found=FINAL.fullmatch(text.strip().rsplit('\n',1)[-1])
    return number(found.group(1)) if found and len(MARKER.findall(text))==1 else None


def last_number(text):
    found=ANY_NUMBER.findall(text)
    return number(found[-1]) if found else None


def plain_label(text):
    return ' '.join(text.casefold().rstrip('.!').split())


def label_set(answers):
    """Distinct answers of a classification dataset, in a fixed order."""
    labels=sorted({a.strip() for a in answers})
    if not 2<=len(labels)<=LABELS:
        raise ValueError(f'Exact label needs 2 to {LABELS} different answers in the dataset. Found {len(labels)}')
    if len({plain_label(l) for l in labels})<len(labels):
        raise ValueError('Some labels differ only in capital letters, spacing or a final period. Use one spelling for each')
    return labels


def parse(text, template):
    """Check a reference answer and return its value."""
    text=text.strip()
    if template=='math-v1':
        if not re.fullmatch(r'[+-]?[0-9]{1,32}(?:\.[0-9]{1,16})?',text):
            raise ValueError('Expected a single decimal number')
        return Decimal(text)
    if template=='label-v1':
        if not text or '\n' in text or len(text)>100 or not plain_label(text):
            raise ValueError('Expected a label on one line of at most 100 characters')
        return text
    if template=='choice-v1':
        found=CHOICE.fullmatch(text)
        if not found or len(text)>4:
            raise ValueError('Expected one letter, such as B, B. or (B)')
        return found.group(1).upper()
    if template=='answer-v1':
        if re.fullmatch(NUMBER,text):
            return number(text)
        value=final_line(text)
        if value is None:
            raise ValueError('Expected a number, or worked steps with a last line such as "Answer: 42" or "#### 42"')
        return value
    try:
        data=json.loads(text,object_pairs_hook=unique)
    except (RecursionError,ValueError):
        raise ValueError('Expected a flat JSON object') from None
    if not isinstance(data,dict) or not data or any(
        isinstance(v,(list,dict)) or (isinstance(v,float) and not math.isfinite(v))
        for v in data.values()):
        raise ValueError('Expected a nonempty flat JSON object with scalar values')
    return data


def lenient(config, reference, candidate, expected):
    """(correct, well formed) for templates that reward a right answer in the wrong form.

    Each reads one answer at a fixed place, so listing several answers does not help.
    """
    text=candidate.strip()
    if config.template=='label-v1':
        return plain_label(text)==plain_label(expected),text in (config.labels or [expected])
    if config.template=='choice-v1':
        found=CHOICE.fullmatch(text)
        if not found:
            return False,False
        shape=reference.strip()
        start,end=CHOICE.fullmatch(shape).span(1)
        return found.group(1).upper()==expected,bool(re.fullmatch(
            re.escape(shape[:start])+('[A-Z]' if shape[start].isupper() else '[a-z]')+re.escape(shape[end:]),text))
    value=final_line(text)
    return (last_number(text) if value is None else value)==expected,value is not None


def score(config, reference, candidate):
    expected=parse(reference,config.template)
    if config.template in ('label-v1','choice-v1','answer-v1'):
        correct,valid=lenient(config,reference,candidate,expected)
        total=(config.correctness*correct+config.format*valid)/(config.correctness+config.format)
        return dict(correctness=float(correct),format=float(valid),total=total)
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
    reference: str = Field(min_length=1,max_length=4096)
    candidate: str = Field(max_length=4096)
