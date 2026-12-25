import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from gradienttensor import cli, store, models, train
from gradienttensor.core import Spec, fixture


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)


def test_split():
    spec = fixture()
    spec.rows.append(spec.rows[0])
    split = Spec.model_validate_json(spec.model_dump_json()).split()
    assert split == fixture().split()
    assert len({r.prompt for rows in split.values() for r in rows}) == 100
    assert [len(rows) for rows in split.values()] == [10,10,80]


def test_api():
    client = TestClient(cli.application('test'))
    assert client.get('/api/jobs').status_code==401
    client.headers['Authorization']='Bearer test'
    assert client.post('/api/jobs',json={'steps':0}).status_code==422
    job = cli.submit(fixture())
    with pytest.raises(sqlite3.IntegrityError):
        cli.submit(fixture())
    client.post(f'/api/jobs/{job}/cancel')
    store.finish(store.connect(),job,'completed')
    assert client.get(f'/api/jobs/{job}').json()['status']=='cancelled'


def test_import_and_train(tmp_path):
    model,tok = models.demo()
    model.save_pretrained(tmp_path/'source')
    tok.save_pretrained(tmp_path/'source')
    spec = fixture()
    spec.model = models.register(tmp_path/'source')
    spec.steps = 2
    ids,labels,n = train.encode(tok,spec.rows[0],128)
    assert labels==[-100]*n+ids[n:]
    job = cli.submit(spec)
    train.run(job)
    folder = tmp_path/'runs'/job
    report = json.loads((folder/'report.json').read_text())
    assert report['reload_verified'] and report['changed']
    assert (folder/'checkpoint-2'/'state.pt').exists()


def test_sentiment_split():
    from gradienttensor.core import sentiment
    spec = sentiment()
    assert Spec.model_validate_json(spec.model_dump_json()) == spec
    assert len(spec.split()['test']) == 10


def test_notebook_roundtrip():
    import base64
    from pathlib import Path
    if not Path('kaggle/GradientTensor.ipynb').exists():
        pytest.skip('Studio source checkout only')
    client = TestClient(cli.application('test'))
    client.headers['Authorization']='Bearer test'
    spec = fixture()
    spec.rows[0].prompt = 'quote " and newline\nprint(123)'
    result = client.post('/api/notebook',json=spec.model_dump())
    assert result.status_code == 200
    cells = result.json()['cells']
    cell = next(''.join(c['source']) for c in cells if ''.join(c['source']).startswith('from gradienttensor.core import sentiment'))
    compile(cell,'job','exec')
    payload = cell.split('b64decode("')[1].split('"')[0]
    assert Spec.model_validate_json(base64.b64decode(payload))==spec


def test_dataset_mapping():
    client = TestClient(cli.application('test'))
    client.headers['Authorization']='Bearer test'
    text = 'q,a\n'+''.join(f'"question,{i}",yes\n' for i in range(10))+'"question,0",yes'
    upload = dict(text=text, format='csv',prompt='q',completion='a')
    result = client.post('/api/datasets',json=upload).json()
    assert result['duplicates']==1
    assert result['rows'][0]['prompt']=='question,0'
    report = client.post('/api/manifest',json={'rows':result['rows']}).json()
    assert report['counts']=={'train':8,'validation':1,'test':1}
    for bad in (text+'\n"question,0",no',text+'\nextra,', 'q,q\n1,2'):
        assert client.post('/api/datasets',json={**upload,'text':bad}).status_code==422
    lines='\n'.join(json.dumps(dict(q=str(i),a='answer')) for i in range(10))
    assert client.post('/api/datasets',json={**upload,'format':'jsonl','text':lines}).status_code==200


def test_rewards():
    from gradienttensor.core import counting
    from gradienttensor.rewards import score,Reward
    math=Reward(correctness=3.,format=1.)
    assert score(math,'3','3.0')['total']==1
    assert score(math,'3','4')['total']==.25
    for bad in ['3 or 4','NaN','3e20','1+2','']:
        assert score(math,'3',bad)['total']==0
    cfg=Reward(template='json-v1',tokens=16)
    assert score(cfg,'{"a":1,"b":2}','{"b":3,"a":1}')['correctness']==.5
    for bad in ['{"a":true}','{"a":1,"a":1}','{"a":NaN}','{"a":1,"b":2}']:
        assert score(cfg,'{"a":1}',bad)['total']==0
    for group in [1,9]:
        with pytest.raises(ValueError):
            Reward(group=group)
    with pytest.raises(ValueError):
        Spec.model_validate({**counting().model_dump(),'rows':fixture().model_dump()['rows']})
    client=TestClient(cli.application('test'))
    client.headers['Authorization']='Bearer test'
    result=client.post('/api/rewards/preview',json=dict(reward=math.model_dump(),reference='2',candidate='1'))
    assert result.json()['total']==.25


def test_quantization_plan():
    from gradienttensor.memory import estimate
    spec = fixture().model_dump()
    with pytest.raises(ValueError):
        Spec.model_validate({**spec,'method':'qlora'})
    spec.update(model='smollm2')
    full = estimate(Spec.model_validate(spec))
    spec.update(method='qlora')
    quant = estimate(Spec.model_validate(spec))
    assert 110_000_000 < quant['base_bytes'] < full['base_bytes']
    client=TestClient(cli.application('test'))
    client.headers['Authorization']='Bearer test'
    assert client.post('/api/memory',json=spec).json()==quant
    spec.update(rank=16)
    assert estimate(Spec.model_validate(spec))['adapter_bytes']==4*quant['adapter_bytes']


def test_history():
    client=TestClient(cli.application('test'))
    assert client.get('/api/history').status_code==401
    client.headers['Authorization']='Bearer test'
    score=dict(loss=.1,accuracy=1.,predictions=['yes'])
    payload=dict(report=dict(job='b'*32,model='demo',hardware='cpu',steps=2,seconds=1.,
        reload_verified=True,before=score,after=score,test_before=score,test_after=score),events=[])
    for _ in range(2):
        assert client.post('/api/history',json=payload).status_code==200
    payload['report']['steps']=3
    assert client.post('/api/history',json=payload).status_code==409
    other=TestClient(cli.application('test'))
    other.headers['Authorization']='Bearer test'
    assert len(other.get('/api/history').json())==1
    assert other.get('/api/history/'+'b'*32).json()['report']['steps']==2


def test_hub_pin(monkeypatch):
    from gradienttensor import hub
    info=dict(sha='a'*40,tags=['gpt2'],siblings=[dict(rfilename=n,size=10)
        for n in ('config.json','tokenizer.json','model.safetensors')])
    monkeypatch.setattr(hub,'metadata',lambda _:info)
    pin=hub.resolve('public/model')['model']
    assert Spec.model_validate({**fixture().model_dump(),'model':pin}).model==pin
    for bad in ('../escape','org/name/branch','https://example.org'):
        with pytest.raises(ValueError):
            hub.resolve(bad)
    info['siblings'][-1]['size']=700_000_000
    with pytest.raises(ValueError):
        hub.resolve('public/model')


def test_cloud_transport(monkeypatch):
    from pathlib import Path
    from gradienttensor import execution,history
    spec=fixture()
    request=execution.CloudJob(owner='example',accelerator='cpu',spec=spec,consent=True)
    with pytest.raises(ValueError):
        execution.CloudJob(owner='example',accelerator='cpu',spec=spec,consent=False)
    def fake(*args):
        if args[0]=='push':
            path=Path(args[2])
            meta=json.loads((path/'kernel-metadata.json').read_text())
            assert meta['is_private'] and not meta['enable_gpu']
            assert sorted(p.name for p in path.iterdir())==['kernel-metadata.json','run.ipynb']
            return 'pushed '+meta['id']
        if args[0]=='status':
            return 'has status "KernelWorkerStatus.COMPLETE"'
        score=dict(loss=.2,accuracy=1.,predictions=['yes'])
        report=dict(job='e'*32,model='demo',hardware='cpu',steps=40,seconds=1.,
            reload_verified=True,config_hash=execution.digest(spec.model_dump_json().encode()),
            before=score,after=score,test_before=score,test_after=score)
        (Path(args[3])/'results.json').write_text(json.dumps(dict(report=report,events=[])))
    monkeypatch.setattr(execution,'cli',fake)
    key=execution.push(request,{})
    execution.sync(key)
    assert history.read('e'*32)['report']['model']=='demo'
    assert execution.environment(True,True)['HF_HUB_OFFLINE']=='1'


def test_device_selection(monkeypatch):
    from gradienttensor import devices, execution
    from gradienttensor.core import counting
    apple=dict(cuda=False,mps=True)
    assert devices.resolve(fixture(),'mps',apple)=='mps'
    assert devices.resolve(fixture(),'auto',apple)=='cpu'
    assert devices.resolve(fixture(),'auto',dict(cuda=True,mps=False))=='cuda'
    assert execution.environment(False,True,'mps')['GT_DEVICE']=='mps'
    with pytest.raises(ValueError,match='supervised'):
        devices.resolve(counting(),'mps',apple)
    with pytest.raises(ValueError,match='CUDA'):
        devices.resolve(Spec.model_validate({**fixture().model_dump(),'model':'smollm2','method':'qlora'}),'mps',apple)
    monkeypatch.setattr(execution,'capabilities',lambda:dict(missing=[]))
    monkeypatch.setattr(execution,'probe',lambda:dict(cuda=False,mps=False))
    client=TestClient(cli.application('test'))
    client.headers['Authorization']='Bearer test'
    assert client.get('/api/devices').json()==dict(cuda=False,mps=False)
    for query in ['device=mps','device=cuda','device=unknown','cpu=true&device=cuda']:
        assert client.post('/api/jobs?'+query,json=fixture().model_dump()).status_code==422
    assert client.get('/api/jobs').json()==[]


def test_resume_exact(tmp_path,monkeypatch):
    from gradienttensor import checkpoints
    import torch
    from safetensors.torch import load_file
    monkeypatch.setenv('GT_DEVICE','cpu')
    spec=fixture()
    spec.steps=2
    parent=cli.submit(spec)
    train.run(parent)
    root=tmp_path/'runs'
    original=root/parent
    continued,device=checkpoints.prepare(original,2,4)
    assert device=='cpu'
    child=cli.submit(continued)
    checkpoints.link(root/child,original,2)
    train.run(child)
    control=cli.submit(continued)
    train.run(control)
    def tensors(job):
        return load_file(root/job/'adapter'/'adapter_model.safetensors')
    expected=tensors(control)
    assert all(torch.equal(expected[k],v) for k,v in tensors(child).items())
    def losses(job):
        rows=store.connect().execute('SELECT payload FROM events WHERE job=? ORDER BY seq',(job,))
        return [e['loss'] for e in map(lambda r:json.loads(r[0]),rows) if 'loss' in e]
    assert losses(parent)+losses(child)==losses(control)
    assert json.loads((root/child/'report.json').read_text())['parent_job']==parent
    with pytest.raises(ValueError):
        checkpoints.prepare(original,2,2)
    (original/'checkpoint-2'/'state.pt').write_bytes(b'bad')
    with pytest.raises(ValueError,match='integrity'):
        checkpoints.prepare(original,2,4)


def test_worker_lease(tmp_path):
    import os
    if os.name!='posix':
        pytest.skip('POSIX lease')
    job=cli.submit(fixture())
    with store.connect() as db:
        with store.worker_lock(tmp_path/'runs'/job):
            db.execute("UPDATE jobs SET status='running' WHERE id=?",(job,))
            store.recover_abandoned(db)
            assert db.execute('SELECT status FROM jobs').fetchone()[0]=='running'
        store.recover_abandoned(db)
        assert db.execute('SELECT status FROM jobs').fetchone()[0]=='failed'
    assert cli.submit(fixture())!=job


def test_sft_cancel_checkpoint(tmp_path,monkeypatch):
    monkeypatch.setenv('GT_DEVICE','cpu')
    spec=fixture()
    spec.steps=5
    job=cli.submit(spec)
    def cancel_on_update(db,key,**values):
        store.event(db,key,**values)
        if values.get('step')==1:
            with db:
                db.execute("UPDATE jobs SET status='cancelling' WHERE id=?",(key,))
    monkeypatch.setattr(train,'event',cancel_on_update)
    train.run(job)
    assert store.connect().execute('SELECT status FROM jobs').fetchone()[0]=='cancelled'
    assert (tmp_path/'runs'/job/'checkpoint-1'/'manifest.json').exists()


def test_playground_guardrails():
    from gradienttensor.playground import Request
    from gradienttensor import play_service
    good=dict(adapters=['a'*32],items=[dict(text='hello')])
    Request(**good)
    for bad in [dict(good,items=[]),dict(good,items=[dict(text='')]),dict(good,tokens=0),dict(good,tokens=257),
                dict(good,adapters=['a'*32,'a'*32]),dict(good,adapters=['../jobs']),
                dict(good,items=[dict(text='x')]*21),dict(good,adapters=['a'*32,'b'*32,'c'*32,'d'*32])]:
        with pytest.raises(ValueError):
            Request(**bad)
    with pytest.raises(ValueError):
        play_service.lookup('../jobs')
    client=TestClient(cli.application('test'))
    assert client.get('/api/playground').status_code==401
    client.headers['Authorization']='Bearer test'
    assert client.get('/api/playground').json()==[]
    assert client.post('/api/sessions',json=good).status_code==422


def test_playground_integrity(tmp_path):
    from gradienttensor.playground import verify
    from gradienttensor.core import digest
    (tmp_path/'weights').write_bytes(b'test')
    verify(tmp_path,{'weights':digest(b'test')})
    for name in ['weights','../outside','absent']:
        with pytest.raises(ValueError):
            verify(tmp_path,{name:digest(b'changed')})


def test_saved_base_tokenizer_matches_original(tmp_path):
    # A resumed run rebuilds the tokenizer from the saved base. It must keep every declared special
    # token and must not emit token_type_ids, which GPT-2 adds to its embeddings.
    model,tok = models.demo()
    tok.bos_token = '<end>'
    model.save_pretrained(tmp_path/'base')
    tok.save_pretrained(tmp_path/'base')
    _,again = models.load(tmp_path/'base')
    for t in (tok,again):
        assert 'token_type_ids' not in t('7 is even?')
    assert (again.bos_token,again.eos_token) == ('<end>','<end>')
    assert again('7 is even?').input_ids == tok('7 is even?').input_ids
