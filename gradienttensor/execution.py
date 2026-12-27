"""Execution transports. The server never imports a training backend."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from importlib.util import find_spec
from typing import Literal

from pydantic import Field

from . import devices, history, memory, store
from .core import BUILTIN, Spec, Strict, digest


from pathlib import Path as _Path
# Found from any working directory, because agents and scripts rarely start in this repository.
PROJECT=_Path(__file__).resolve().parents[1]


def shipped(path,name):
    """A file or folder of the repository, or its copy inside an installed package (see scripts/release.py)."""
    source=PROJECT/path
    return source if source.exists() else _Path(__file__).resolve().parent/'bundled'/name


TEMPLATE=shipped('kaggle/GradientTensor.ipynb','GradientTensor.ipynb')


class CloudJob(Strict):
    spec: Spec
    owner: str = Field(pattern=r'^[a-zA-Z0-9][a-zA-Z0-9_-]{0,49}$')
    accelerator: Literal['cpu','gpu']
    consent: Literal[True]


def capabilities():
    packages=['torch','transformers','peft','trl','bitsandbytes']
    return dict(kaggle=bool(shutil.which('kaggle')),
                missing=[p for p in packages if find_spec(p) is None])


def probe():
    if 'torch' in capabilities()['missing']:
        return dict(cuda=False,mps=False)
    proc=subprocess.run([sys.executable,'-m','gradienttensor.devices'],
                        capture_output=True,text=True,timeout=45)
    if proc.returncode:
        raise ValueError('Could not load PyTorch. Check the local training installation.')
    return json.loads(proc.stdout)


def environment(cpu,offline,device='auto'):

    env={**os.environ,'USE_TF':'0'}
    env['GT_DEVICE']='cpu' if cpu else device
    if device=='mps':
        env['PYTORCH_ENABLE_MPS_FALLBACK']='0'
    if cpu:
        env.update(CUDA_VISIBLE_DEVICES='',ACCELERATE_USE_CPU='true')
    if offline:
        env['HF_HUB_OFFLINE']='1'
    return env


def local_check(spec,cpu,device="auto"):
    needed={'torch','transformers','peft'}
    if spec.reward:
        needed.add('trl')
    if spec.method=='qlora':
        needed.add('bitsandbytes')
        if cpu:
            raise ValueError('QLoRA requires CUDA')
    missing=needed.intersection(capabilities()['missing'])
    if missing:
        raise ValueError('Missing local packages: '+', '.join(sorted(missing)))
    if cpu and device not in ('auto','cpu'):
        raise ValueError('Conflicting compute options')
    requested='cpu' if cpu else device
    hardware=probe() if requested!='cpu' else dict(cuda=False,mps=False)
    return devices.resolve(spec,requested,hardware)


def cli(*args):
    try:
        proc=subprocess.run(['kaggle','kernels',*args],capture_output=True,text=True,timeout=120)
    except (OSError,subprocess.TimeoutExpired) as exc:
        raise ValueError('Kaggle CLI unavailable or timed out. Check your Kaggle notebooks before retrying.') from exc
    if proc.returncode:
        if '429' in proc.stdout+proc.stderr:
            raise ValueError('Kaggle is rate limiting requests. Wait several minutes before retrying.')
        raise ValueError('Kaggle request failed. Check kaggle auth login, username and compute quota.')
    return proc.stdout


def push(request,notebook,source=None):
    if request.spec.method=='qlora' and request.accelerator!='gpu':
        raise ValueError('QLoRA requires a Kaggle GPU')
    if request.spec.precision=='fast' and request.accelerator!='gpu':
        raise ValueError('Precision fast requires a Kaggle GPU')
    if request.accelerator=='gpu':
        memory.refuse(request.spec)
    key=uuid.uuid4().hex[:16]
    ref=upload(request.owner,key,request.accelerator=='gpu',notebook,source)
    with store.connect() as db:
        db.execute('INSERT INTO cloud(id,ref,status,hash) VALUES (?,?,?,?)',
                   (key,ref,'submitted',digest(request.spec.model_dump_json().encode())))
    return key


def upload(owner,key,gpu,notebook,source):
    ref=f'{owner}/gradienttensor-{key}'
    meta=dict(id=ref,title=f'GradientTensor {key}',code_file='run.ipynb',language='python',
              kernel_type='notebook',is_private=True,enable_gpu=gpu,enable_internet=True,
              dataset_sources=[],competition_sources=[],
              kernel_sources=list(source) if isinstance(source,(list,tuple)) else [source] if source else [])
    with tempfile.TemporaryDirectory() as tmp:
        from pathlib import Path
        path=Path(tmp)
        (path/'kernel-metadata.json').write_text(json.dumps(meta))
        (path/'run.ipynb').write_text(json.dumps(notebook))
        args=['push','-p',tmp]
        if gpu:
            args.extend(['--accelerator','NvidiaTeslaT4'])
        output=cli(*args)
        if ref.lower() not in output.lower():
            # The CLI exits normally when Kaggle refuses a push, e.g. at the concurrent GPU session limit.
            reason=next((line.strip()[:200] for line in output.splitlines() if 'error' in line.lower()),'')
            raise ValueError(f'Submission not confirmed. {reason} Check your Kaggle notebooks before retrying.'.replace('  ',' '))
    return ref


def sync(key):
    with store.connect() as db:
        row=db.execute('SELECT * FROM cloud WHERE id=?',(key,)).fetchone()
        if not row:
            raise ValueError('Unknown run')
        if row['status'] in ('complete','error','cancelled','failed'):
            return
        changed=db.execute('UPDATE cloud SET checked=? WHERE id=? AND checked<?',
                           (time.time(),key,time.time()-15)).rowcount
        if not changed:
            return
    ref=row['ref']
    state=remote_status(ref)
    report=None
    if state=='complete':
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            cli('output',ref,'-p',tmp,'--file-pattern','^(results|failure)\\.json$','-o')
            result=Path(tmp)/'results.json'
            if not result.is_file() and (Path(tmp)/'failure.json').is_file():
                # The notebook finished but its training worker crashed: the output is attachable
                # and may hold sealed checkpoints for recovery.
                with store.connect() as db:
                    db.execute("UPDATE cloud SET status='failed' WHERE id=?",(key,))
                return
            if not result.is_file() or result.stat().st_size>6_000_000:
                raise ValueError('Kaggle report unavailable. Check notebook output.')
            data=history.Result.model_validate_json(result.read_bytes())
            if getattr(data.report,'config_hash',None)!=row['hash']:
                raise ValueError('The downloaded report does not match the submitted configuration.')
            report=history.save(data)
    with store.connect() as db:
        db.execute('UPDATE cloud SET status=?,report=? WHERE id=?',(state,report,key))


def notebook(spec):
    import base64
    from pathlib import Path
    if not spec.model.startswith('hf:') and spec.model not in BUILTIN:
        raise ValueError('Imported models are not uploaded. Attach the model folder yourself in the standalone Kaggle notebook.')
    if not TEMPLATE.is_file():
        raise ValueError('The Kaggle notebook template is missing. Install GradientTensor from a clone with: pip install -e .')
    template = json.loads(TEMPLATE.read_text())
    encoded = base64.b64encode(spec.model_dump_json().encode()).decode()
    cell = next(c for c in template['cells'] if 'job_file = None\n' in c['source'])
    cell['source'] = [
        'import base64\n' + f'spec = Spec.model_validate_json(base64.b64decode("{encoded}"))\n'
        if line.startswith('spec = Spec.model_validate_json') else line
        for line in cell['source'] if not line.startswith(('# Optional:', 'job_file ='))]
    template['cells'][0]['source'] = [
        f'# GradientTensor · {spec.objective.upper()}\n',
        f'{spec.model} · {len(spec.rows)} examples · {spec.steps} steps. ',
        'This notebook contains your data. Keep it private. Enable Internet and select a GPU. ',
        'Run all cells and download results.json and gradienttensor-run.zip.']
    return template



class Resume(Strict):
    step: int = Field(ge=1,le=999)
    total: int = Field(ge=2,le=1000)


class CloudResume(Resume):
    consent: Literal[True]


def cloud_parent(key):
    """Resume source for a Kaggle run: a completed report, or checkpoints recovered from a failed run."""
    with store.connect() as db:
        row=db.execute('SELECT * FROM cloud WHERE id=?',(key,)).fetchone()
        found=db.execute('SELECT * FROM recovered WHERE id=?',(key,)).fetchone()
    if row and row['status']=='complete' and row['report']:
        report=history.read(row['report'])['report']
        return row,dict(job=report['job'],steps=report.get('checkpoint_steps',[]),
                        device=report.get('device'),objective=report['objective'])
    if row and found:
        return row,dict(job=found['job'],steps=json.loads(found['steps']),
                        device=found['device'],objective=found['objective'])
    raise ValueError('Completed Kaggle output or recovered checkpoints required')


def recover(key):
    """Find sealed checkpoints in the published output of a Kaggle run that stopped with an error.

    The run is identified by the job.json whose hash matches the submitted configuration, so files
    from other runs in the same output are ignored. Only manifests are downloaded here.
    """
    from pathlib import Path
    with store.connect() as db:
        row=db.execute('SELECT * FROM cloud WHERE id=?',(key,)).fetchone()
    if not row:
        raise ValueError('Unknown run')
    if row['status']!='failed':
        raise ValueError('Recovery applies to Kaggle runs whose training worker failed inside a finished notebook. '
                         'Kaggle does not attach outputs of notebooks that ended in an error.')
    with tempfile.TemporaryDirectory() as tmp:
        cli('output',row['ref'],'-p',tmp,'--file-pattern',
            r'^lab/runs/[a-f0-9]{32}/(job\.json|(grpo/)?checkpoint-[0-9]{1,4}/manifest\.json)$','-o')
        runs=Path(tmp)/'lab'/'runs'
        match=[p.parent for p in runs.glob('*/job.json') if digest(p.read_bytes())==row['hash']]
        if len(match)!=1:
            raise ValueError('No run with the submitted configuration in the Kaggle output')
        folder=match[0]
        spec=Spec.model_validate_json((folder/'job.json').read_bytes())
        steps,devices=[],set()
        for manifest in list(folder.glob('checkpoint-*/manifest.json'))+list(folder.glob('grpo/checkpoint-*/manifest.json')):
            info=json.loads(manifest.read_text())
            if info.get('job')==folder.name and manifest.parent.name==f'checkpoint-{info.get("step")}':
                steps.append(info['step'])
                devices.add(info['signature']['device'])
    if not steps:
        raise ValueError('The failed run published no sealed checkpoints. Start it again.')
    if len(devices)!=1 or devices-{'cpu','cuda'}:
        raise ValueError('Checkpoints from an unsupported or mixed device')
    steps=sorted(set(steps),reverse=True)
    with store.connect() as db:
        db.execute("""INSERT INTO recovered(id,job,steps,device,objective,planned) VALUES (?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET job=excluded.job,steps=excluded.steps,device=excluded.device,
            objective=excluded.objective,planned=excluded.planned,checked=CURRENT_TIMESTAMP""",
            (key,folder.name,json.dumps(steps),devices.pop(),spec.objective,spec.steps))
    return dict(job=folder.name,steps=steps)


def resume_cloud(key,request):
    from pathlib import Path
    row,parent=cloud_parent(key)
    job=parent['job']
    if request.step not in parent['steps'] or request.total<=request.step:
        raise ValueError('Choose an available checkpoint and a higher target step')
    if parent['device'] not in ('cpu','cuda'):
        raise ValueError('Only CPU or CUDA checkpoints can continue on Kaggle')
    with tempfile.TemporaryDirectory() as tmp:
        cli('output',row['ref'],'-p',tmp,'--file-pattern',rf'^lab/runs/{job}/job\.json$','-o')
        source=Path(tmp)/'lab'/'runs'/job/'job.json'
        if not source.is_file() or digest(source.read_bytes())!=row['hash']:
            raise ValueError('Original Kaggle configuration missing or changed')
        original=Spec.model_validate_json(source.read_bytes())
    spec=Spec.model_validate({**original.model_dump(),'steps':request.total})
    payload=notebook(spec)
    cell=next(c for c in payload['cells'] if 'job = submit(spec)\n' in c['source'])
    index=cell['source'].index('job = submit(spec)\n')
    code=f"""from gradienttensor import checkpoints
parents = list(Path('/kaggle/input').rglob('lab/runs/{job}/job.json'))
if len(parents)!=1:
    raise RuntimeError('Expected exactly one matching Kaggle parent run')
parent = parents[0].parent
checkpoints.verify(parent,{request.step},spec)
job = submit(spec)
checkpoints.link(Path(os.environ['GT_HOME'])/'runs'/job,parent,{request.step})
"""
    cell['source'][index:index+1]=code.splitlines(True)
    req=CloudJob(spec=spec,owner=row['ref'].split('/')[0],consent=request.consent,
                 accelerator='gpu' if parent['device']=='cuda' else 'cpu')
    return push(req,payload,source=row['ref'])


def remote_status(ref):
    raw=cli('status',ref).lower()
    match=re.search(r'\b(queued|running|complete|error|cancelled|canceled)\b',raw.split('has status')[-1])
    if not match:
        raise ValueError('Unknown Kaggle state. Open the notebook for details.')
    state=match.group().replace('canceled','cancelled')
    return state
