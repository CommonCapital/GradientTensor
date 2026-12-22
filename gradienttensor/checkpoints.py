"""Immutable checkpoints. Each continuation owns a fresh run directory.

SFT checkpoints are written by GradientTensor at <run>/checkpoint-N. GRPO checkpoints are written by
TRL at <run>/grpo/checkpoint-N and sealed afterwards. In both cases manifest.json is the commit marker:
a directory without it (for example after a crash mid-save) is never offered for resume.
"""
import hashlib
import json
import random
import re
import shutil
from importlib.metadata import version
from pathlib import Path
from .core import Spec, digest


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def settings(spec):
    return digest(spec.model_dump_json(exclude={'steps'}).encode())


def signature(folder,spec,device):
    packages=['torch','peft','transformers']
    if spec.method=='qlora':
        packages.append('bitsandbytes')
    if spec.objective=='grpo':
        packages.append('trl')
    return dict(schema=1,settings=settings(spec),device=device,
                packages={p:version(p) for p in packages},
                base={p.name:file_hash(p) for p in sorted((folder/'base').iterdir()) if p.is_file()},
                splits=file_hash(folder/'splits.json'))


ROOTS=('.','grpo')
NAME=re.compile('checkpoint-([1-9][0-9]{0,3})')


def checkpoints(folder):
    steps=set()
    for root in ROOTS:
        for p in (folder/root).glob('checkpoint-*'):
            match=NAME.fullmatch(p.name)
            if match and p.is_dir() and not p.is_symlink() and (p/'manifest.json').is_file():
                steps.add(int(match.group(1)))
    return sorted(steps,reverse=True)


def location(folder,step):
    for root in ROOTS:
        path=folder/root/f'checkpoint-{step}'
        if (path/'manifest.json').is_file():
            return path
    raise ValueError('Checkpoint unavailable or missing its manifest')


def seal(path,step,signature,job):
    """Record hashes of a finished TRL checkpoint. Only flat, regular files are accepted."""
    files={}
    for item in sorted(path.iterdir()):
        if item.name=='manifest.json':
            continue
        if item.is_symlink() or not item.is_file():
            raise ValueError('Unexpected entry in checkpoint: '+item.name)
        files[item.name]=file_hash(item)
    for name in ('adapter_model.safetensors','optimizer.pt','trainer_state.json'):
        if name not in files:
            raise ValueError('Incomplete GRPO checkpoint: '+name)
    state=json.loads((path/'trainer_state.json').read_text())
    if state.get('global_step')!=step:
        raise ValueError('Checkpoint step mismatch')
    tmp=path/'manifest.json.tmp'
    tmp.write_text(json.dumps(dict(signature=signature,step=step,files=files,job=job,format='trl'),sort_keys=True))
    tmp.rename(path/'manifest.json')


def save(folder,step,model,optimizer,signature):
    import torch
    import numpy as np
    device=signature['device']
    tmp=folder/'pending'
    tmp.mkdir()
    model.save_pretrained(tmp)
    state=np.random.get_state()
    torch.save(dict(step=step,optimizer=optimizer.state_dict(),python=random.getstate(),
        numpy=(state[0],state[1].tolist(),*state[2:]),rng=torch.get_rng_state(),
        mps=torch.mps.get_rng_state() if device=='mps' else None,
        cuda=torch.cuda.get_rng_state_all() if device=='cuda' else []),tmp/'state.pt')
    files={name:file_hash(tmp/name) for name in ('adapter_model.safetensors','state.pt')}
    manifest=dict(signature=signature,step=step,files=files,job=folder.name)
    (tmp/'manifest.json').write_text(json.dumps(manifest,sort_keys=True))
    tmp.rename(folder/f'checkpoint-{step}')
    for old in checkpoints(folder)[2:]:
        shutil.rmtree(folder/f'checkpoint-{old}')


def verify(parent,step,spec):
    if not 0<step<spec.steps:
        raise ValueError('Resume requires a target step above the saved step')
    path=location(parent,step)
    info=json.loads((path/'manifest.json').read_text())
    if info['job']!=parent.name or info['step']!=step or info['signature']['settings']!=settings(spec):
        raise ValueError('Checkpoint configuration mismatch')
    expected_format='trl' if spec.objective=='grpo' else None
    if info.get('format')!=expected_format or path.parent.name!=('grpo' if expected_format else parent.name):
        raise ValueError('Checkpoint format does not match the objective')
    names=set(info['files'])
    if expected_format and {p.name for p in path.iterdir()}-{'manifest.json'}!=names:
        raise ValueError('Checkpoint integrity check failed')
    for name in names:
        if Path(name).name!=name or file_hash(path/name)!=info['files'][name]:
            raise ValueError('Checkpoint integrity check failed')
    return info['signature']


def prepare(parent,step,total):
    spec=Spec.model_validate_json((parent/'job.json').read_bytes())
    updated=Spec.model_validate({**spec.model_dump(),'steps':total})
    sig=verify(parent,step,updated)
    return updated,sig['device']


def restore(path,step,model,optimizer,device):
    """SFT only. GRPO resumes through TRL, which restores its own optimizer, scheduler and RNG state."""
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    weights=load_file(path/'adapter_model.safetensors')
    result=set_peft_model_state_dict(model,weights)
    if result.unexpected_keys or any('lora_' in k for k in result.missing_keys):
        raise ValueError('Adapter parameters do not match')
    state=torch.load(path/'state.pt',weights_only=True,map_location='cpu')
    if state['step']!=step:
        raise ValueError('Step mismatch')
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['python'])
    rng=state['numpy']
    np.random.set_state((rng[0],np.asarray(rng[1],dtype=np.uint32),*rng[2:]))
    torch.set_rng_state(state['rng'])
    if device=='cuda':
        torch.cuda.set_rng_state_all(state['cuda'])
    if device=='mps':
        torch.mps.set_rng_state(state['mps'])


def link(child,parent,step):
    (child/'resume.json').write_text(json.dumps(dict(parent=str(parent.resolve()),step=step)))
