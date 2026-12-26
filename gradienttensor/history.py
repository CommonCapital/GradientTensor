import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .store import connect


class Metrics(BaseModel):
    model_config = ConfigDict(strict=True,allow_inf_nan=False)
    loss: float
    accuracy: float = Field(ge=0,le=1)
    predictions: list[str] = Field(max_length=500)
    cut: int | None = Field(default=None,ge=0)  # Answers that reached the token limit. Missing in older reports.


class Range(BaseModel):
    model_config = ConfigDict(strict=True,allow_inf_nan=False)
    correct: int = Field(ge=0)
    n: int = Field(ge=1)
    low: float = Field(ge=0,le=1)
    high: float = Field(ge=0,le=1)


class Example(BaseModel):
    model_config = ConfigDict(strict=True)
    prompt: str
    reference: str
    before: str
    after: str


class Comparison(BaseModel):
    model_config = ConfigDict(strict=True)
    before: Range
    after: Range
    improved: list[int]
    regressed: list[int]
    collapsed: bool
    examples: list[Example] = Field(max_length=5)


class Point(BaseModel):
    model_config = ConfigDict(strict=True,allow_inf_nan=False)
    step: int = Field(ge=0,le=1000)
    loss: float
    accuracy: float = Field(ge=0,le=1)


class HeldOut(BaseModel):
    model_config = ConfigDict(strict=True)
    validation: int = Field(ge=0)
    test: int = Field(ge=0)


class DataChecks(BaseModel):
    model_config = ConfigDict(strict=True,allow_inf_nan=False)
    similar: int = Field(ge=0)
    leaks: HeldOut
    partial: bool
    longest: int = Field(ge=1)
    median: float = Field(ge=1)
    limit: int = Field(ge=1)
    budget: int = Field(ge=1)
    unreachable: HeldOut


class Report(BaseModel):
    model_config = ConfigDict(strict=True,allow_inf_nan=False,extra='allow')
    job: str = Field(pattern='^[0-9a-f]{32}$')
    model: str = Field(min_length=1,max_length=256)
    hardware: str = Field(max_length=200)
    steps: int = Field(ge=1,le=1000)
    objective: Literal['sft','grpo']='sft'
    method: Literal['lora','qlora']='lora'
    split_hash: str | None=Field(default=None,pattern='^[0-9a-f]{64}$')
    seconds: float = Field(ge=0)
    peak_bytes: int | None=Field(default=None,ge=0)
    reload_verified: bool
    before: Metrics
    after: Metrics
    test_before: Metrics
    test_after: Metrics
    comparison: dict[Literal['validation','test'],Comparison] | None=None
    data: DataChecks | None=None
    progress: list[Point] = Field(default=[],max_length=100)

    @model_validator(mode='after')
    def stages(self):
        # Not a declared field: filling it in would make a stored older report differ from the same report imported again.
        found=(self.model_extra or {}).get('stage_seconds')
        if found is not None and not (isinstance(found,dict) and len(found)<=20 and all(len(k)<=30 and type(v) in (int,float) and v>=0 for k,v in found.items())):
            raise ValueError('Invalid stage_seconds')
        return self


class Result(BaseModel):
    report: Report
    events: list[dict] = Field(max_length=3000)

    @model_validator(mode='after')
    def check_size(self):
        if len(json.dumps(self.model_dump(),ensure_ascii=False,allow_nan=False).encode())>6_000_000:
            raise ValueError('Maximum report size is 6 MB')
        return self


def save(result):
    payload=json.dumps(result.model_dump(),sort_keys=True,ensure_ascii=False,allow_nan=False)
    key=result.report.job
    with connect() as db:
        db.execute('INSERT OR IGNORE INTO history(id,payload) VALUES (?,?)',(key,payload))
        if db.execute('SELECT payload FROM history WHERE id=?',(key,)).fetchone()[0]!=payload:
            raise ValueError('This run ID already has a different report')
    return key


def summaries():
    with connect() as db:
        rows=db.execute("""SELECT id,created,json_extract(payload,'$.report.model') AS model,
              json_extract(payload,'$.report.method') AS method,
              json_extract(payload,'$.report.objective') AS objective,
              json_extract(payload,'$.report.hardware') AS hardware
              FROM history ORDER BY rowid DESC""")
        return [dict(row) for row in rows]


def read(key):
    with connect() as db:
        row=db.execute('SELECT payload FROM history WHERE id=?',(key,)).fetchone()
        return json.loads(row[0]) if row else None
