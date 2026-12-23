import json

import pytest

from gradienttensor import checkpoints, cli, memory, models, store, train
from gradienttensor.core import QWEN, Pair, Spec, counting, digest, fixture, layers, sentiment
from gradienttensor.rewards import Reward


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')


def small(**extra):
    rows=[Pair(prompt=f'{i} plus one is',completion=str(i+1)) for i in range(12)]  # 10 train
    return Spec(**{**dict(model='demo',steps=3,lr=.01,rank=4,seed=7,rows=rows),**extra})


def run(spec):
    job=cli.submit(spec)
    train.run(job)
    return job


def events(job,key):
    rows=store.connect().execute('SELECT payload FROM events WHERE job=? ORDER BY seq',(job,))
    return [e[key] for e in (json.loads(r[0]) for r in rows) if key in e]


def adapter(root,job):
    from safetensors.torch import load_file
    return load_file(root/'runs'/job/'adapter'/'adapter_model.safetensors')


def resume(root,parent,step,total):
    spec,_=checkpoints.prepare(root/'runs'/parent,step,total)
    child=cli.submit(spec)
    checkpoints.link(root/'runs'/child,root/'runs'/parent,step)
    train.run(child)
    return child


def same(a,b):
    import torch
    return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)


def test_existing_configurations_keep_their_hash():
    """Recorded before alpha, dropout, targets and accumulation existed. If this fails, saved checkpoints
    and submitted Kaggle runs no longer match their configuration. Do not update the values."""
    rows=[dict(prompt=f'Üñï "q" \\ {i}\n\u2028 😀',completion='é/<&>') for i in range(12)]
    old=lambda lr:Spec(rows=rows,lr=lr,rank=8,model=QWEN,method='qlora',steps=100)
    for spec,job,settings in (
        (fixture(),'ff3a6933b7df77f082cf210f4962b4881b067522c5f9246e5e4817d993b769e6',
         '58f10bf331b7a21862be3f120c573d392155552af93272d3046631974ddb88bd'),
        (sentiment(),'5b2640233557cf4f54a88febe90065fb9461a5ec7b6cbcebcadc497cb8bf7ad2',
         '581f155bb2ade562ca48e529a5d584fef5bd1d9f8a5b4d48931c8bbff092bc7f'),
        (counting(),'7d70283f05a553e9a7e768220f05444554b7950ecbe1d35ef3485952f03b374e',
         '17faa2ca1cb2365b7780235f8abcf9194c613e1d556377a0f3a261ea71652130'),
        (old(1e-4),'b99704aa71f9a6b1d77c93808304068a16ac669a8fbfa6d46adf44ce0f740f11',
         'bbc2f29a4c3ee14c6d818f2ec6f2bde4e8b9e91bf101f874a5ce269715bea814'),
        (old(1.5e-7),'e90e3836d996f81d7c6952dbe686cd352a94ab0cb0e0ef811efb90380cdba325',
         'b44d77bcf5f2ceb7c5b57d1f06d7d2bb0c3827412c776d5466101a6f8b4909b1')):
        assert digest(spec.model_dump_json().encode())==job
        assert checkpoints.settings(spec)==settings


def test_equal_settings_are_one_configuration():
    plain=small()
    assert small(alpha=8,dropout=0,targets=['c_attn'],accumulation=1).model_dump_json()==plain.model_dump_json()
    assert not {'alpha','dropout','targets','accumulation'}&plain.model_dump().keys()
    a=small(alpha=16,dropout=.1,targets=['mlp.c_fc','c_attn'],accumulation=4)
    assert a.targets==['c_attn','mlp.c_fc'] and Spec.model_validate_json(a.model_dump_json())==a
    assert Spec.model_validate({**a.model_dump(),'steps':9}).lora()==a.lora()
    changed=[small(alpha=16),small(dropout=.1),small(targets=['mlp.c_fc']),small(accumulation=2),plain]
    assert len({checkpoints.settings(s) for s in changed})==len(changed)


def test_rejects_settings_the_model_cannot_use():
    for bad in (dict(targets=['q_proj']),dict(targets=[]),dict(model=QWEN,targets=['c_attn']),dict(alpha=0),dict(alpha=257),
                dict(dropout=.6),dict(dropout=float('nan')),dict(accumulation=0),dict(accumulation=17),dict(targets=['.*'])):
        with pytest.raises(ValueError):
            small(**bad)
    assert small(model=QWEN,targets=['down_proj','q_proj']).targets==['q_proj','down_proj']


def test_adapter_uses_the_settings(tmp_path):
    spec=small(alpha=6,dropout=.2,targets=list(layers('demo')[0]),accumulation=2)
    job=run(spec)
    config=json.loads((tmp_path/'runs'/job/'adapter'/'adapter_config.json').read_text())
    assert (config['r'],config['lora_alpha'],config['lora_dropout'])==(4,6,.2)
    weights=adapter(tmp_path,job)
    # Every selected layer of both blocks, and the size the memory estimate assumes.
    assert len(weights)==2*2*4
    assert sum(w.numel() for w in weights.values())*16==memory.estimate(spec)['adapter_bytes']
    report=json.loads((tmp_path/'runs'/job/'report.json').read_text())
    assert report['settings']['alpha']==6 and report['settings']['accumulation']==2
    text=(tmp_path/'runs'/job/'adapter'/'README.md').read_text()
    assert 'alpha 6, dropout 0.2, layers c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj, 2 examples per update' in text


def test_accumulation_averages_consecutive_examples():
    # With a negligible learning rate both runs see the same examples, dropout draws and weights in order,
    # past the end of the ten training examples.
    single=events(run(small(steps=16,lr=1e-12)),'loss')
    windows=events(run(small(steps=4,lr=1e-12,accumulation=4)),'loss')
    expected=[sum(single[4*s:4*s+4])/4 for s in range(4)]
    assert windows==pytest.approx(expected,abs=1e-5)


def test_resume_with_dropout_and_accumulation(tmp_path):
    extra=dict(alpha=6,dropout=.3,targets=['c_attn','mlp.c_proj'],accumulation=3)
    parent=run(small(steps=2,**extra))
    child=resume(tmp_path,parent,2,5)
    control=run(small(steps=5,**extra))
    assert events(parent,'loss')+events(child,'loss')==events(control,'loss')
    assert same(adapter(tmp_path,child),adapter(tmp_path,control))
    # Dropout is active in training, otherwise this would not test its random state.
    assert not same(adapter(tmp_path,control),adapter(tmp_path,run(small(steps=5,**{**extra,'dropout':0}))))


@pytest.mark.parametrize('stop',[2,5],ids=['within-epoch','across-epoch'])
def test_grpo_accumulation_and_resume(tmp_path,monkeypatch,stop):
    pytest.importorskip('trl')
    from gradienttensor import grpo
    def dense(config,reference,candidate):
        value=(sum(map(ord,candidate))%7)/6
        return dict(correctness=value,format=1.,total=value)
    monkeypatch.setattr(grpo,'score',dense)
    extra=dict(objective='grpo',reward=Reward(group=4,tokens=2,temperature=1.),dropout=.2,accumulation=3)
    parent=run(small(steps=stop,**extra))
    child=resume(tmp_path,parent,stop,7)
    control=run(small(steps=7,**extra))
    # One event per update. No prompt is skipped: ten prompts in groups of three, so the last update of each pass has one group.
    assert events(control,'rollouts')==[12,12,12,4,12,12,12]
    assert events(parent,'reward')+events(child,'reward')==events(control,'reward')
    assert same(adapter(tmp_path,child),adapter(tmp_path,control))


def test_grpo_with_fewer_prompts_than_groups(monkeypatch):
    pytest.importorskip('trl')
    from gradienttensor import grpo
    monkeypatch.setattr(grpo,'score',lambda c,r,x:dict(correctness=0.,format=1.,total=(sum(map(ord,x))%7)/6))
    job=run(small(steps=2,objective='grpo',reward=Reward(group=4,tokens=2,temperature=1.),accumulation=16))
    assert events(job,'rollouts')==[40,40]
