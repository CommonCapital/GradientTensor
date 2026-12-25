import json
import shutil

import pytest

from gradienttensor import cli, store, models, train, checkpoints
from gradienttensor.core import Pair, Spec
from gradienttensor.rewards import Reward

pytest.importorskip('trl')


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')
    from gradienttensor import grpo

    # A random tiny model almost never emits a valid number, so every group would be flat and
    # nothing would update. A dense, deterministic score keeps real updates in these tests.
    def dense(config,reference,candidate):
        value=(sum(map(ord,candidate))%7)/6
        return dict(correctness=value,format=1.,total=value)
    monkeypatch.setattr(grpo,'score',dense)


def spec(steps):
    # 12 prompts: 10 train, so one epoch is 10 single-prompt updates.
    rows=[Pair(prompt=f'{i} plus one is',completion=str(i+1)) for i in range(12)]
    return Spec(model='demo',objective='grpo',steps=steps,lr=.01,rank=4,seed=7,rows=rows,
                reward=Reward(group=4,tokens=2,temperature=1.))


def events(job,key):
    rows=store.connect().execute('SELECT payload FROM events WHERE job=? ORDER BY seq',(job,))
    return [e[key] for e in map(lambda r:json.loads(r[0]),rows) if key in e]


def tensors(root,job):
    from safetensors.torch import load_file
    return load_file(root/job/'adapter'/'adapter_model.safetensors')


def resume(root,parent,step,total):
    continued,device=checkpoints.prepare(root/parent,step,total)
    assert device=='cpu'
    child=cli.submit(continued)
    checkpoints.link(root/child,root/parent,step)
    train.run(child)
    return child


@pytest.mark.parametrize('stop,total',[(3,6),(12,15)],ids=['within-epoch','across-epoch'])
def test_grpo_resume_matches_uninterrupted(tmp_path,stop,total):
    import torch
    root=tmp_path/'runs'
    parent=cli.submit(spec(stop))
    train.run(parent)
    assert checkpoints.checkpoints(root/parent)[0]==stop
    assert (root/parent/'grpo'/f'checkpoint-{stop}'/'manifest.json').is_file()
    child=resume(root,parent,stop,total)
    control=cli.submit(spec(total))
    train.run(control)
    assert events(parent,'reward')+events(child,'reward')==events(control,'reward')
    expected=tensors(root,control)
    resumed=tensors(root,child)
    assert expected.keys()==resumed.keys()
    assert all(torch.equal(expected[k],resumed[k]) for k in expected)
    report=json.loads((root/child/'report.json').read_text())
    assert report['parent_job']==parent and report['resumed_from']==stop
    assert total in report['checkpoint_steps']


def test_one_gpu_unless_the_checkpoint_used_more(tmp_path):
    from gradienttensor.grpo import gpus
    def saved(size):
        (tmp_path/'trainer_state.json').write_text(json.dumps(dict(train_batch_size=size)))
        return tmp_path
    assert gpus(0,8)==0 and gpus(1,8)==1 and gpus(2,8)==1
    assert gpus(2,8,saved(8))==1 and gpus(0,8,saved(8))==0
    # Runs from before this rule had one group per GPU, and resuming must not change that.
    assert gpus(2,8,saved(16))==2
    for available in (0,1,4):
        with pytest.raises(ValueError,match='trained with 2 GPUs'):
            gpus(available,8,saved(16))


def test_trainer_gets_one_group_per_update(tmp_path,monkeypatch):
    """The setting must reach TRL, which otherwise counts every visible GPU."""
    import trl
    seen=[]
    class Stop(Exception):
        pass
    class Args(trl.GRPOConfig):
        def __post_init__(self):
            self._n_gpu=2  # What the trainer finds on Kaggle's T4 option.
    def build(self,*a,args=None,**k):
        seen.append((args.n_gpu,args.train_batch_size))
        raise Stop
    monkeypatch.setattr(trl,'GRPOConfig',Args)
    monkeypatch.setattr(trl.GRPOTrainer,'__init__',build)
    from gradienttensor import grpo
    class Tok:
        pad_token=eos_token='x'
    job=spec(2)
    monkeypatch.setattr(grpo,'render',lambda *a:'p')
    with pytest.raises(Stop):
        grpo.optimize(None,Tok(),job,job.rows,tmp_path,None,'j',dict(device='cuda'))
    assert seen==[(1,4)]


def test_grpo_checkpoint_integrity_and_cancel(tmp_path,monkeypatch):
    from gradienttensor import grpo
    root=tmp_path/'runs'
    job=cli.submit(spec(4))
    train.run(job)
    ckpt=root/job/'grpo'/'checkpoint-4'
    files=json.loads((ckpt/'manifest.json').read_text())['files']
    assert {'adapter_model.safetensors','optimizer.pt','scheduler.pt','trainer_state.json'}<=set(files)
    with pytest.raises(ValueError,match='above the saved step'):
        checkpoints.prepare(root/job,4,4)
    # An unsealed directory (crash during save) is never offered.
    shutil.copytree(ckpt,root/job/'grpo'/'checkpoint-9')
    (root/job/'grpo'/'checkpoint-9'/'manifest.json').unlink()
    assert checkpoints.checkpoints(root/job)==[4]
    # Extra or changed files fail verification.
    (ckpt/'extra.bin').write_bytes(b'x')
    with pytest.raises(ValueError,match='integrity'):
        checkpoints.prepare(root/job,4,6)
    (ckpt/'extra.bin').unlink()
    (ckpt/'optimizer.pt').write_bytes(b'bad')
    with pytest.raises(ValueError,match='integrity'):
        checkpoints.prepare(root/job,4,6)

    # Cancelling seals a checkpoint at the step where training stopped.
    other=cli.submit(spec(8))
    original=grpo.event
    def cancel_after_two(db,key,**values):
        original(db,key,**values)
        if values.get('step')==2:
            with db:
                db.execute("UPDATE jobs SET status='cancelling' WHERE id=?",(key,))
    monkeypatch.setattr(grpo,'event',cancel_after_two)
    train.run(other)
    assert store.connect().execute('SELECT status FROM jobs WHERE id=?',(other,)).fetchone()[0]=='cancelled'
    # TRL checks for cancellation before logging step 2, so the request is honoured after step 3:
    # the next safe boundary, as for SFT.
    assert checkpoints.checkpoints(root/other)==[3]
