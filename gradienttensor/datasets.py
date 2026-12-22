import csv
import io
import json
from typing import Literal

from pydantic import Field, ValidationError

from .core import Strict, Spec, digest


class Upload(Strict):
    format: Literal['csv', 'jsonl']
    text: str = Field(max_length=6_000_000)
    prompt: str = ''
    completion: str = ''


def records(upload):
    stream = io.StringIO(upload.text.removeprefix('\ufeff'), newline='')
    if upload.format == 'csv':
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        if len(set(names)) != len(names):
            raise ValueError('CSV headers must be unique')
        yield from reader
    else:
        for i, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Invalid JSON on line {i}') from exc


def inspect(upload):
    columns = []
    examples = []
    for i, row in enumerate(records(upload), 1):
        if i > 5000:
            raise ValueError('Maximum 5,000 records')
        if not isinstance(row, dict) or None in row:
            raise ValueError(f'Invalid record {i}. Check the field count.')
        if not columns:
            columns = list(row)
            if len(columns)<2 or any(not k.strip() or k.strip()!=k for k in columns):
                raise ValueError('Use at least two named columns without surrounding spaces')
        examples.append(row)
    if not examples:
        raise ValueError('Empty dataset')
    if not upload.prompt and not upload.completion:
        return dict(columns=columns, count=len(examples))
    if upload.prompt == upload.completion or not {upload.prompt,upload.completion} <= set(columns):
        raise ValueError('Choose two different columns')
    try:
        spec = Spec(rows=[dict(prompt=r.get(upload.prompt),completion=r.get(upload.completion))
                          for r in examples])
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = first['loc']
        where = f'Record {loc[1]+1}, {loc[2]}: ' if len(loc)==3 else ''
        raise ValueError(where + first['msg']) from exc
    return dict(rows=spec.rows, duplicates=len(examples)-len(spec.rows))


def manifest(spec):
    splits = spec.split()
    raw = json.dumps([r.model_dump() for r in spec.rows], sort_keys=True).encode()
    return dict(id=digest(raw), counts={k:len(v) for k,v in splits.items()},
                preview={k:v[:5] for k,v in splits.items()},
                longest=max(len(r.prompt)+1+len(r.completion) for r in spec.rows))
