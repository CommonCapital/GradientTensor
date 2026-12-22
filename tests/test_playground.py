import io
import json
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gradienttensor import cli, store, models, train, play_service, execution, history
from gradienttensor.core import fixture


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)


def client():
    c=TestClient(cli.application('test'))
    c.headers['Authorization']='Bearer test'
    return c


def trained(steps,lr):
    spec=fixture()
    spec.steps=steps
    spec.lr=lr
    job=cli.submit(spec)
    train.run(job)
    return job


def wait(c,key):
    for _ in range(600):
        s=c.get('/api/sessions/'+key).json()
        if s['status'] not in play_service.PENDING:
            return s
        time.sleep(.2)
    raise AssertionError('session did not finish')


def test_local_session_library_and_import(tmp_path):
    a=trained(2,.003)
    b=trained(3,.01)
    c=client()
    library={e['id']:e for e in c.get('/api/playground').json()}
    assert set(library)=={a,b} and library[a]['base_key']==library[b]['base_key']
    assert library[a]['kind']=='local' and library[a]['test_size']==10

    held=c.get(f'/api/playground/{a}/prompts').json()
    assert held['split']=='test' and len(held['items'])==10 and held['items'][0]['reference']
    request=dict(adapters=[a,b],items=held['items'][:3]+[dict(text='7 is even?')],tokens=3,
                 decoding=dict(mode='sample',temperature=.9,top_p=.9,seed=5))
    s=wait(c,c.post('/api/sessions',json=request).json()['id'])
    assert s['status']=='complete',s['error']
    r=s['result']
    assert [col['id'] for col in r['columns']]==['base',a,b]
    assert len(r['items'])==4 and 'exact' not in r['items'][3]['outputs']['base']
    assert r['summary']['base']['scored']==3 and r['decoding']['seed']==5
    assert all(0<o['tokens']<=3 for i in r['items'] for o in i['outputs'].values())
    # Sampling reseeds per prompt, so an identical session reproduces every column.
    again=wait(c,c.post('/api/sessions',json=request).json()['id'])['result']
    assert [i['outputs'] [b]['text'] for i in again['items']]==[i['outputs'][b]['text'] for i in r['items']]
    listed=c.get('/api/sessions').json()
    assert len(listed)==2 and listed[0]['prompts']==4

    assert c.put('/api/adapters/'+a,json=dict(label='rank 4 · lr 3e-3',notes='first try')).json()['label']=='rank 4 · lr 3e-3'
    assert c.post(f'/api/adapters/{a}/verify').json()['ok']
    archive=c.get('/api/adapters/'+a)
    assert archive.status_code==200
    assert c.get('/api/playground').json()[-1]['exports']['count']==1
    names=zipfile.ZipFile(io.BytesIO(archive.content)).namelist()
    assert 'manifest.json' in names and 'adapter/adapter_model.safetensors' in names
    dup=c.post('/api/adapters/import',content=archive.content).json()
    assert not dup['created']
    assert c.delete('/api/adapters/'+a).status_code==422

    # Without its run, the exported ZIP imports as a library adapter and reuses run b's identical base.
    with store.connect() as db:
        db.execute('DELETE FROM history WHERE id=?',(a,))
    imported=c.post('/api/adapters/import',content=archive.content).json()
    assert imported['created']
    entry={e['id']:e for e in c.get('/api/playground').json()}[imported['id']]
    assert entry['kind']=='imported' and entry['base_run']==b
    assert c.get(f'/api/playground/{imported["id"]}/prompts').status_code==422
    s=wait(c,c.post('/api/sessions',json=dict(request,adapters=[imported['id']],decoding={})).json()['id'])
    assert s['status']=='complete',s['error']
    assert c.delete('/api/adapters/'+imported['id']).status_code==200
    assert not (tmp_path/'adapters'/imported['id']).exists()
    assert c.delete('/api/sessions/'+s['id']).status_code==200


def test_rejects_unsafe_archives():
    def pack(files):
        out=io.BytesIO()
        with zipfile.ZipFile(out,'w') as z:
            for name,body in files.items():
                z.writestr(name,body)
        return out.getvalue()
    body=b'weights'
    manifest=dict(job='a'*32,model='demo',method='lora',objective='sft',base={'config.json':'b'*64},
                  adapter={'adapter_model.safetensors':play_service.hashlib.sha256(body).hexdigest()})
    good={'manifest.json':json.dumps(manifest),'adapter/adapter_model.safetensors':body}
    for bad in [dict(good,**{'../escape':b'x'}),dict(good,**{'adapter/../x':b'x'}),
                {'adapter/adapter_model.safetensors':body},
                dict(good,**{'adapter/adapter_model.safetensors':b'changed'}),
                dict(good,**{'adapter/extra.bin':b'x'}),
                dict(good,**{'manifest.json':json.dumps(dict(manifest,method='full'))})]:
        with pytest.raises(ValueError):
            play_service.import_archive(pack(bad))
    with pytest.raises(ValueError):
        play_service.import_archive(b'not a zip')
    assert play_service.import_archive(pack(good))['created']


def test_kaggle_session(monkeypatch,tmp_path):
    # The packaged notebook is absent inside Kaggle workers, so use a minimal stand-in template.
    template=tmp_path/'template.ipynb'
    template.write_text(json.dumps(dict(cells=[dict(cell_type='markdown',source=[])]*3)))
    monkeypatch.setattr(play_service,'TEMPLATE',template)
    score=dict(loss=.2,accuracy=1.,predictions=['yes'])
    def report(job,base='c'):
        return dict(job=job,model='distilgpt2',hardware='T4',steps=40,seconds=1.,reload_verified=True,
                    before=score,after=score,test_before=score,test_after=score,
                    base={'model.safetensors':base*64},adapter={'adapter_model.safetensors':job[0]*64})
    for job in ['a'*32,'b'*32,'d'*32]:
        history.save(history.Result(report=report(job,'e' if job[0]=='d' else 'c'),events=[]))
    with store.connect() as db:
        for i,job in enumerate(['a'*32,'b'*32,'d'*32]):
            db.execute("INSERT INTO cloud(id,ref,status,report) VALUES (?,?,'complete',?)",(str(i),'me/run-'+job[0],job))
        db.execute("INSERT INTO jobs VALUES (?,'completed','')",('f'*32,))
    sent={}
    def fake(*args):
        if args[0]=='push':
            meta=json.loads((Path(args[2])/'kernel-metadata.json').read_text())
            sent.update(meta=meta,notebook=json.loads((Path(args[2])/'run.ipynb').read_text()))
            return 'pushed '+meta['id']
        if args[0]=='status':
            return 'has status "KernelWorkerStatus.COMPLETE"'
        request=json.loads(row['request'])
        columns=[dict(id='base')]+[dict(id=k) for k in request['adapters']]
        out=dict(id=row['id'],columns=columns,items=[{}]*len(request['items']),summary={})
        (Path(args[3])/'comparison.json').write_text(json.dumps(out))
    monkeypatch.setattr(execution,'cli',fake)
    c=client()
    request=dict(adapters=['a'*32,'b'*32],items=[dict(text='Review: fine.\nSentiment:',reference='positive')])
    assert 'Authorize' in c.post('/api/sessions',json=request).json()['detail']
    assert 'same base' in c.post('/api/sessions',json=dict(request,adapters=['a'*32,'d'*32],consent=True)).json()['detail']
    started=c.post('/api/sessions',json=dict(request,consent=True)).json()
    assert started['status']=='submitted' and started['location']=='kaggle'
    assert sent['meta']['kernel_sources']==['me/run-a','me/run-b'] and sent['meta']['is_private']
    assert not sent['meta']['enable_gpu']
    code=''.join(sent['notebook']['cells'][-1]['source'])
    assert 'compare(base,adapters' in code
    with store.connect() as db:
        row=db.execute('SELECT * FROM sessions WHERE id=?',(started['id'],)).fetchone()
    done=c.get('/api/sessions/'+started['id']).json()
    assert done['status']=='complete' and len(done['result']['columns'])==3
