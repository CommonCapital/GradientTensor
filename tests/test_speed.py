"""Stage times, batches of short examples, and 16-bit training. A CPU can run it too, slowly, so the calculations are tested here."""
import json

import pytest

from gradienttensor import checkpoints, cli, devices, history, memory, models, speed, store, train
from gradienttensor.core import Pair, Spec, sentiment
from gradienttensor.rewards import Reward

FAST=dict(precision='fast')


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')
    monkeypatch.setattr('torch.cuda.is_available',lambda:False)


@pytest.fixture
def allowed(monkeypatch):
    monkeypatch.setattr(devices,'FAST',('cuda','cpu'))


def small(**extra):
    rows=[Pair(prompt=f'{i} plus one is',completion=str(i+1)) for i in range(12)]
    return Spec(**{**dict(model='demo',steps=5,lr=.01,rank=4,seed=7,rows=rows),**extra})


def reinforce(monkeypatch,**extra):
    pytest.importorskip('trl')
    from gradienttensor import grpo
    monkeypatch.setattr(grpo,'score',lambda c,r,x:dict(correctness=0.,format=1.,total=(sum(map(ord,x))%7)/6))
    return small(objective='grpo',reward=Reward(group=4,tokens=2,temperature=1.),**extra)


def run(spec):
    job=cli.submit(spec)
    train.run(job)
    return job


def adapter(root,job):
    from safetensors.torch import load_file
    return load_file(root/'runs'/job/'adapter'/'adapter_model.safetensors')


def resume(root,parent,step,total):
    continued,_=checkpoints.prepare(root/'runs'/parent,step,total)
    child=cli.submit(continued)
    checkpoints.link(root/'runs'/child,root/'runs'/parent,step)
    train.run(child)
    return child


def test_clock_counts_every_second_once():
    time=[0.]
    clock=speed.Clock(now=lambda:time[0])
    def spend(seconds):
        time[0]+=seconds
    spend(1)
    with clock('learning'):
        spend(2)
        with clock('writing'):
            spend(4)
        spend(8)
    with pytest.raises(RuntimeError),clock('writing'):
        spend(16)
        raise RuntimeError
    clock.switch('checking')
    spend(32)
    assert clock.report()==dict(setup=1,learning=10,writing=20,checking=32)


def test_default_is_unchanged():
    spec=small()
    assert 'precision' not in spec.model_dump() and spec.model_dump_json()==small(precision='standard').model_dump_json()
    assert small(**FAST).model_dump()['precision']=='fast'
    assert memory.estimate(small(**FAST))['base_bytes']*2==memory.estimate(spec)['base_bytes']


def test_limits():
    gpu,cpu=dict(cuda=True,mps=False),dict(cuda=False,mps=True)
    assert devices.resolve(small(**FAST),'auto',gpu)=='cuda'
    for requested,hardware in (('auto',cpu),('cpu',gpu),('mps',cpu)):
        with pytest.raises(ValueError,match='CUDA'):
            devices.resolve(small(**FAST),requested,hardware)
    from types import SimpleNamespace
    from gradienttensor import execution
    with pytest.raises(ValueError,match='Kaggle GPU'):
        execution.push(SimpleNamespace(spec=small(**FAST),accelerator='cpu',owner='nobody'),{})
    with pytest.raises(ValueError,match='16 bits'):
        small(model='smollm2',method='qlora',**FAST)
    with pytest.raises(ValueError,match='Gemma'):
        small(model='gemma3-chat-'+'a'*64,**FAST)


def test_reports_have_stage_times():
    report=history.read(run(small()))['report']
    assert set(report['stage_seconds'])=={'setup','scoring','learning','saving','checking'}
    assert abs(sum(report['stage_seconds'].values())-report['seconds'])<1
    # The same report without them, as written by older versions, stays the same when imported again.
    old={k:v for k,v in report.items() if k!='stage_seconds'}
    assert 'stage_seconds' not in history.Report.model_validate(old).model_dump()
    with pytest.raises(ValueError,match='stage_seconds'):
        history.Report.model_validate(dict(old,stage_seconds=dict(learning='long')))


@pytest.mark.parametrize('kind',['sft','grpo'])
def test_fast_training(tmp_path,monkeypatch,allowed,kind):
    import torch
    make=(lambda **e:reinforce(monkeypatch,**e)) if kind=='grpo' else small
    extra=dict(FAST,dropout=.1,accumulation=2)
    control=run(make(steps=5,**extra))
    weights=adapter(tmp_path,control)
    assert all(w.dtype==torch.float32 for w in weights.values())
    again=adapter(tmp_path,resume(tmp_path,run(make(steps=2,**extra)),2,5))
    assert all(torch.equal(weights[k],again[k]) for k in weights)
    report=history.read(control)['report']
    assert report['settings']['precision']=='fast' and report['reload_verified']
    if kind=='grpo':
        assert {'writing','rewards'}<=set(report['stage_seconds'])


def test_fast_follows_standard(tmp_path,allowed):
    """Without dropout or sampling both modes do the same steps, so the results must nearly agree."""
    import torch
    a,b=(run(small(steps=3,lr=.001,**e)) for e in ({},FAST))
    one,two=adapter(tmp_path,a),adapter(tmp_path,b)
    for k in one:
        if 'lora_B' in k:
            assert torch.nn.functional.cosine_similarity(one[k].flatten(),two[k].flatten(),dim=0)>.99
    x,y=(history.read(j)['report'] for j in (a,b))
    assert abs(x['after']['loss']-y['after']['loss'])<.02
    # The logged loss is not the scaled one.
    first=[next(e['loss'] for e in history.read(j)['events'] if 'loss' in e) for j in (a,b)]
    assert abs(first[0]-first[1])<.02


def test_fast_with_recomputed_activations(tmp_path,monkeypatch,allowed):
    import torch
    spec=reinforce(monkeypatch,steps=3,dropout=.1,**FAST)
    from gradienttensor import grpo
    real=grpo.optimize
    found=[]
    for recompute in (False,True):
        monkeypatch.setattr(grpo,'optimize',lambda *a:real(*a[:-2],recompute,a[-1]))
        found.append(adapter(tmp_path,run(spec)))
    assert all(torch.equal(found[0][k],found[1][k]) for k in found[0])


def test_overflow_stops_the_run(monkeypatch,allowed):
    monkeypatch.setattr(speed,'SCALE',2.**40)
    with pytest.raises(ArithmeticError,match='precision standard'):
        run(small(steps=2,**FAST))


def test_batches_fit_the_window():
    lengths=[5,90,12,12,40,7,64,3]
    for room in (90,128,512):
        found=speed.batches(lengths,room)
        assert sorted(i for b in found for i in b)==list(range(len(lengths)))
        assert all(len(b)==1 or len(b)*max(lengths[i] for i in b)<=room for b in found)
    assert speed.batches([10]*8,512)==[list(range(8))]
    assert speed.batches([300]*3,512)==[[0],[1],[2]]
    assert speed.batches([600,10],512)==[[0],[1]]


def test_batching_settings():
    assert 'batching' not in small(batching=False,accumulation=2).model_dump()
    on=small(batching=True,accumulation=2)
    assert on.model_dump()['batching'] is True and memory.estimate(on)==memory.estimate(small(accumulation=2))
    with pytest.raises(ValueError,match='accumulation of 2'):
        small(batching=True)
    with pytest.raises(ValueError,match='supervised'):
        small(batching=True,accumulation=2,objective='grpo',reward=Reward())


@pytest.mark.parametrize('kind',['gpt2','llama','qwen3','gemma3_text'])
def test_batched_losses_equal_single_ones(kind):
    import torch
    from transformers import AutoConfig,AutoModelForCausalLM
    torch.manual_seed(0)
    size=dict(n_embd=32,n_layer=2,n_head=2) if kind=='gpt2' else dict(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=2,num_key_value_heads=1,head_dim=16)
    net=AutoModelForCausalLM.from_config(AutoConfig.for_model(kind,vocab_size=64,**size)).float().eval()
    draw=torch.Generator().manual_seed(1)
    examples=[]
    for n,starts in ((30,(25,)),(7,(3,)),(19,(4,5,6,12,18)),(4,(1,2,3))):  # Different lengths, answers and earlier replies.
        ids=torch.randint(1,64,(n,),generator=draw).tolist()
        labels=[t if (i in starts or (len(starts)==1 and i>=starts[0])) else -100 for i,t in enumerate(ids)]
        examples.append((ids,labels,starts[0]))
    alone=torch.stack([net(torch.tensor([i]),labels=torch.tensor([l])).loss for i,l,_ in examples])
    grads=torch.autograd.grad(alone.sum(),[p for p in net.parameters()])
    together=speed.losses(net,examples,'cpu')
    torch.testing.assert_close(together,alone,atol=1e-5,rtol=1e-5)
    for a,b in zip(grads,torch.autograd.grad(together.sum(),[p for p in net.parameters()])):
        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-4)


def uneven(**extra):
    rows=[Pair(prompt='x'*(1+3*i),completion='yes, '*(1+i%3)) for i in range(12)]
    return small(**{**dict(rows=rows,accumulation=4,batching=True),**extra})


def test_batched_training_follows_single(tmp_path,monkeypatch):
    import torch
    # GPT-2 has dropout of its own, which draws other random numbers for other shapes. Without it nothing may differ.
    made=train.demo
    def plain():
        base,tok=made()
        for module in base.modules():
            if isinstance(module,torch.nn.Dropout):
                module.p=0.
        return base,tok
    monkeypatch.setattr(train,'demo',plain)
    seen=[]
    real=speed.losses
    monkeypatch.setattr(speed,'losses',lambda net,examples,device:(seen.append((net.training,len(examples))),real(net,examples,device))[1])
    a,b=run(uneven(batching=False,lr=.001)),run(uneven(lr=.001))
    sizes=[n for training,n in seen if training]
    assert sum(sizes)==5*4 and len(sizes)<sum(sizes)  # Every example is used once, in fewer passes.
    one,two=adapter(tmp_path,a),adapter(tmp_path,b)
    for k in one:
        torch.testing.assert_close(one[k],two[k],atol=1e-6,rtol=1e-5)
    x,y=(history.read(j) for j in (a,b))
    assert y['report']['settings']['batching'] is True and 'batching' not in x['report']['settings']
    for part in ('before','after','test_before','test_after'):
        assert abs(x['report'][part]['loss']-y['report'][part]['loss'])<1e-5
    logged=[[e['loss'] for e in r['events'] if 'loss' in e] for r in (x,y)]
    assert logged[0]==pytest.approx(logged[1],abs=1e-5)


@pytest.mark.parametrize('extra',[{},FAST])
def test_batched_resume(tmp_path,allowed,extra):
    import torch
    extra=dict(extra,dropout=.2)
    weights=adapter(tmp_path,run(uneven(steps=5,**extra)))
    again=adapter(tmp_path,resume(tmp_path,run(uneven(steps=2,**extra)),2,5))
    assert all(torch.equal(weights[k],again[k]) for k in weights)
