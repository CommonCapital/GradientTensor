import csv
import io
import json
from typing import Literal

from pydantic import Field, ValidationError

from .core import Pair, Strict, digest, split_indices, unique_rows

MAX_ROWS = 5000
MAX_TEXT = 20_000_000
MAX_PARQUET = 100_000_000
# Role names used by OpenAI-style and ShareGPT-style datasets.
ROLES = dict(system='system',user='user',human='user',assistant='assistant',gpt='assistant')


class Upload(Strict):
    format: Literal['csv', 'jsonl']
    text: str = Field(max_length=MAX_TEXT)
    prompt: str = ''
    completion: str = ''
    messages: str = ''   # Column holding whole conversations, instead of prompt and completion.
    skip: bool = False   # Leave out records that cannot be used instead of stopping at the first one.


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


def holds_bytes(kind):
    """Images and audio are stored as bytes, often inside a struct or list."""
    import pyarrow.types as t
    if t.is_binary(kind) or t.is_large_binary(kind) or t.is_fixed_size_binary(kind) or t.is_binary_view(kind):
        return True
    if t.is_dictionary(kind):
        return holds_bytes(kind.value_type)
    return any(holds_bytes(kind.field(i).type) for i in range(kind.num_fields))


def parquet(body):
    """Read the first records of a Parquet file as JSONL, so mapping works as for any other file."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError('Reading Parquet needs the pyarrow package on the studio host: python -m pip install pyarrow') from exc
    try:
        file = pq.ParquetFile(pa.BufferReader(body))
        schema = file.schema_arrow
        if len(set(schema.names)) != len(schema.names):
            raise ValueError('Column names must be unique')
        names = [f.name for f in schema if not holds_bytes(f.type)]
        if not names:
            raise ValueError('This file has no text columns')
        lines, size, total = [], 0, file.metadata.num_rows
        for batch in file.iter_batches(batch_size=200, columns=names, use_threads=False):
            for row in batch.to_pylist():
                line = json.dumps(row, ensure_ascii=False, default=str)
                size += len(line)+1
                if len(lines) == MAX_ROWS or size > MAX_TEXT:
                    break
                lines.append(line)
            else:
                continue
            break
    except pa.ArrowException as exc:
        raise ValueError('This Parquet file could not be read. It may be damaged or use an unsupported type.') from exc
    if total and not lines:
        raise ValueError('The first record is too large')
    return dict(text='\n'.join(lines), total=total, dropped=[n for n in schema.names if n not in names])


def conversation(value):
    """A list of messages as one example: the last reply is the answer, everything before it is context."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = None
    if not isinstance(value, list) or not value or not all(isinstance(m, dict) for m in value):
        raise ValueError('Expected a list of messages')
    turns = []
    for i, m in enumerate(value, 1):
        name = m.get('role') or m.get('from')
        role = ROLES.get(name) if isinstance(name, str) else None
        content = m.get('content') if m.get('content') is not None else m.get('value')
        if role is None:
            raise ValueError(f'Message {i} has an unsupported role: {str(name)[:40]}. Use system, user and assistant')
        if m.get('tool_calls') or m.get('function_call'):
            raise ValueError(f'Message {i} calls a tool. Tool calls are not supported')
        if not isinstance(content, str):
            raise ValueError(f'Message {i} has no text content')
        if role == 'system' and not content.strip():
            continue
        turns.append(dict(role=role, content=content))
    if len(turns) < 2 or turns[-1]['role'] != 'assistant' or turns[-2]['role'] != 'user':
        raise ValueError('A conversation must end with a user message and an assistant reply')
    return Pair(history=turns[:-2], prompt=turns[-2]['content'], completion=turns[-1]['content'])


def looks_like_chat(value):
    if isinstance(value, str) and value.lstrip().startswith('['):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return False
    return (isinstance(value, list) and bool(value)
            and all(isinstance(m, dict) and ({'role','content'} <= m.keys() or {'from','value'} <= m.keys()) for m in value))


def convert(row, upload):
    if upload.messages:
        return conversation(row.get(upload.messages))
    return Pair(prompt=row.get(upload.prompt), completion=row.get(upload.completion))


def explain(exc):
    if not isinstance(exc, ValidationError):
        return str(exc)
    first = exc.errors()[0]
    loc = first['loc']
    where = {'history':'an earlier message'}.get(loc[0], loc[0])+': ' if loc else ''
    return where + first['msg']


def inspect(upload):
    columns = []
    examples = []
    for i, row in enumerate(records(upload), 1):
        if i > MAX_ROWS:
            raise ValueError('Maximum 5,000 records')
        if not isinstance(row, dict) or None in row:
            raise ValueError(f'Invalid record {i}. Check the field count.')
        if not columns:
            columns = list(row)
            if not columns or any(not k.strip() or k.strip()!=k for k in columns):
                raise ValueError('Use named columns without surrounding spaces')
        examples.append(row)
    if not examples:
        raise ValueError('Empty dataset')
    if not upload.prompt and not upload.completion and not upload.messages:
        # A few bad records should not hide the column, so most of the first ones decide.
        head = examples[:20]
        chat = [c for c in columns if 2*sum(looks_like_chat(r.get(c)) for r in head) > len(head)]
        if len(columns) < 2 and not chat:
            raise ValueError('Use at least two named columns, or one column of conversations')
        return dict(columns=columns, count=len(examples), chat=chat)
    if upload.messages:
        if upload.prompt or upload.completion or upload.messages not in columns:
            raise ValueError('Choose one conversation column')
    elif upload.prompt == upload.completion or not {upload.prompt,upload.completion} <= set(columns):
        raise ValueError('Choose two different columns')
    usable, problems = [], []
    for i, row in enumerate(examples, 1):
        try:
            usable.append(convert(row, upload))
        except ValueError as exc:
            problem = f'Record {i}, {explain(exc)}'
            if not upload.skip:
                raise ValueError(problem) from exc
            problems.append(problem)
    try:
        rows = unique_rows(usable, upload.skip)
    except ValueError as exc:
        raise ValueError(f'{exc}. {len(problems)} records were skipped. First: {problems[0]}' if problems else str(exc)) from exc
    answers = {r.question(): r for r in rows}
    conflicts = sum(answers[r.question()] != r for r in usable)
    if conflicts:
        problems.append(f'{conflicts} repeat a prompt with a different answer')
    return dict(rows=rows, duplicates=len(usable)-len(rows)-conflicts,
                skipped=len(examples)-len(usable)+conflicts, problems=problems[:5])


def manifest(rows):
    splits = {k:[rows[i] for i in v] for k,v in split_indices(len(rows)).items()}
    raw = json.dumps([r.model_dump() for r in rows], sort_keys=True).encode()
    return dict(id=digest(raw), counts={k:len(v) for k,v in splits.items()},
                preview={k:v[:5] for k,v in splits.items()}, conversations=sum(bool(r.history) for r in rows),
                longest=max(sum(len(t.content)+1 for t in r.history)+len(r.prompt)+1+len(r.completion) for r in rows))
