"""Public Llama-style, Qwen, Mistral, Gemma 3 and hybrid Nemotron models, used straight from Hugging Face.

add() reads only the small files and the headers of the weight files (a few MB), so a model can be checked and
its memory estimated on a computer that could never hold it. The weights themselves are downloaded where the
model is trained: on Kaggle, they never pass through this computer.

A model ID is hf:OWNER/NAME@COMMIT#FAMILY or ...#FAMILY-chat. Checks need torch and transformers, so the studio
and command line call request(), which runs them in a separate process.
"""
import atexit
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from . import hub, local, store
from .core import hosted

SITE = 'https://huggingface.co'


def parts(model):
    repo,rest = model[3:].split('@')
    return repo,rest.split('#')[0]


def read(repo, revision, name, limit, start=None):
    """A file, or its first `limit` bytes when start=True."""
    headers = {'Range':f'bytes=0-{limit-1}'} if start else {}
    with urlopen(Request(f'{SITE}/{repo}/resolve/{revision}/{name}',headers=headers),timeout=60) as response:
        raw = response.read(limit if start else limit+1)
    if not start and len(raw)>limit:
        raise ValueError(f'{name} is too large')
    return raw


def header(repo, revision, name):
    """The table of tensors at the start of a weight file, without its weights."""
    raw = read(repo,revision,name,1_000_000,start=True)
    if len(raw)<8:
        raise ValueError(f'{name} is damaged')
    size = struct.unpack('<Q',raw[:8])[0]
    if not 2<=size<=local.HEADER:
        raise ValueError(f'{name} is damaged')
    if len(raw)<8+size:
        raw = read(repo,revision,name,8+size,start=True)
    return local.table(raw[8:8+size],name)


def add(repo, revision=None):
    """Check a public model and register it here without its weights."""
    found = hub.lookup(repo,revision)
    repo,sha,files = found['repo'],found['revision'],found['files']
    if not files.get('config.json') or not files.get('tokenizer.json'):
        raise ValueError('The repository needs config.json and tokenizer.json')
    root = store.ROOT/'hub'
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)/'model'
        path.mkdir()
        (path/'config.json').write_bytes(read(repo,sha,'config.json',1_000_000))
        local.configuration(path)
        if local.SINGLE in files:
            names = [local.SINGLE]
        elif local.INDEX in files:
            (path/local.INDEX).write_bytes(read(repo,sha,local.INDEX,local.TEXT_FILE))
            names = local.shards(path)
        else:
            raise ValueError('The repository has no safetensors weights')
        size = sum(files.get(n) or 0 for n in names)
        if not all(files.get(n) for n in names):
            raise ValueError('The repository lists weight files that it does not have')
        if size>local.WEIGHTS:
            raise ValueError(f'The weights have {size/1e9:.1f} GB. The limit is {local.WEIGHTS/1e9:.0f} GB')
        (path/local.HEADERS).write_text(json.dumps({n:header(repo,sha,n) for n in names}))
        for name in ('tokenizer.json',)+local.OPTIONAL:
            if files.get(name):
                (path/name).write_bytes(read(repo,sha,name,local.TEXT_FILE))
        tok,talks = local.examine(path)
        local.check_weights(path)
        model = f'hf:{repo}@{sha}#{local.family(path)}'+('-chat' if talks else '')
        fetched = sum(p.stat().st_size for p in path.iterdir())
        target = local.folder(model)
        if not target.exists():
            path.rename(target)
    local.remember(model,name=repo,bos='' if talks else local.leading_bos(tok),license=found['license'])
    return dict(id=model,name=repo,revision=sha,license=found['license'],chat=talks,weight_bytes=size,downloaded_bytes=fetched)


def ready(model):
    """Make sure the small files are here, as on a fresh Kaggle machine, and that they fit the ID."""
    if not local.folder(model).is_dir():
        if os.getenv('HF_HUB_OFFLINE')=='1':
            raise ValueError('This model has not been added on this computer. Add it first or allow downloads')
        found = add(*parts(model))['id']
        if found!=model:
            raise ValueError(f'The model does not match its ID. Expected {model}, found {found}')
    return local.folder(model)


def assemble(model, download=None):
    """A folder with the checked small files and links to the weights. Links, because Kaggle's output disk is small.

    download=None follows HF_HUB_OFFLINE. The folder is removed when this process ends.
    """
    from huggingface_hub import snapshot_download
    small = ready(model)
    repo,sha = parts(model)
    table = json.loads((small/local.HEADERS).read_text())
    offline = os.getenv('HF_HUB_OFFLINE')=='1' if download is None else not download
    source = Path(snapshot_download(repo,revision=sha,token=False,local_files_only=offline,allow_patterns=list(table)))
    path = Path(tempfile.mkdtemp(prefix='gradienttensor-'))
    atexit.register(shutil.rmtree,path,ignore_errors=True)
    for file in small.iterdir():
        if file.name!=local.HEADERS:
            shutil.copyfile(file,path/file.name)
    for name,tensors in table.items():
        if not (source/name).is_file():
            raise FileNotFoundError(f'{name} of {repo} is not on this computer')
        if local.header(source/name)!={k:(d,tuple(s)) for k,(d,s) in tensors.items()}:
            raise ValueError(f'{name} differs from the published file')
        (path/name).symlink_to((source/name).resolve())
    return path


def request(repo, revision=None):
    """add() in a process of its own."""
    from . import execution
    if not re.fullmatch(hub.REPO,repo):
        raise ValueError('Use a public owner/model ID')
    try:
        proc = subprocess.run([sys.executable,'-m','gradienttensor.published',repo,*([revision] if revision else [])],
                              capture_output=True,text=True,timeout=900,env=execution.environment(True,False))
    except subprocess.TimeoutExpired as exc:
        raise ValueError('Checking the model took too long. Try again') from exc
    try:
        answer = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError,IndexError):
        raise ValueError('The model could not be checked. This needs PyTorch and transformers on this computer') from None
    if 'error' in answer:
        raise ValueError(answer['error'])
    return answer


if __name__=='__main__':
    # Libraries may print, so the result is always the last line.
    try:
        result = add(*sys.argv[1:3])
    except ImportError as exc:
        result = dict(error=f'Missing local package: {exc.name}')
    except (ValueError,OSError,KeyError) as exc:
        result = dict(error=str(exc)[:500])
    print('\n'+json.dumps(result),flush=True)
