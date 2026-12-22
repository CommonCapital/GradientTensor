import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gradienttensor import cli, store, models, train, execution
from gradienttensor.core import counting, digest


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)


def test_recover_failed_kaggle_grpo(monkeypatch,tmp_path):
    spec=counting()
    config=spec.model_dump_json()
    job,decoy='a'*32,'b'*32
    signature=dict(device='cpu',settings='x')
    files={
        f'lab/runs/{job}/job.json':config,
        f'lab/runs/{job}/grpo/checkpoint-10/manifest.json':json.dumps(dict(job=job,step=10,signature=signature,format='trl')),
        f'lab/runs/{job}/grpo/checkpoint-15/manifest.json':json.dumps(dict(job=job,step=15,signature=signature,format='trl')),
        # A manifest copied from another run, and an unrelated run in the same output, are ignored.
        f'lab/runs/{job}/grpo/checkpoint-12/manifest.json':json.dumps(dict(job=decoy,step=12,signature=signature)),
        f'lab/runs/{decoy}/job.json':counting().model_copy(update={'steps':3}).model_dump_json(),
    }
    pushed={}
    def fake(*args):
        if args[0]=='output':
            pattern=re.compile(args[args.index('--file-pattern')+1])
            for name,body in files.items():
                if pattern.fullmatch(name):
                    path=Path(args[3])/name
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text(body)
            return ''
        if args[0]=='status':
            return 'has status "KernelWorkerStatus.COMPLETE"'
        if args[0]=='push':
            meta=json.loads((Path(args[2])/'kernel-metadata.json').read_text())
            pushed.update(meta=meta,notebook=json.loads((Path(args[2])/'run.ipynb').read_text()))
            return 'pushed '+meta['id']
        raise AssertionError(args)
    monkeypatch.setattr(execution,'cli',fake)
    template=tmp_path/'template.ipynb'
    template.write_text(json.dumps(dict(cells=[dict(cell_type='markdown',source=[]),
        dict(cell_type='code',source=['job_file = None\n','spec = Spec.model_validate_json(Path(job_file).read_text())\n','job = submit(spec)\n'])])))
    monkeypatch.setattr(execution,'TEMPLATE',template)
    with store.connect() as db:
        db.execute("INSERT INTO cloud(id,ref,status,hash) VALUES ('k1','me/gradienttensor-k1','running',?)",(digest(config.encode()),))
        db.execute("INSERT INTO cloud(id,ref,status,hash) VALUES ('k3','me/gradienttensor-k3','error',?)",(digest(config.encode()),))
        db.execute("INSERT INTO cloud(id,ref,status,hash) VALUES ('k2','me/gradienttensor-k2','complete',?)",(digest(config.encode()),))
    client=TestClient(cli.application('test'))
    client.headers['Authorization']='Bearer test'
    # The notebook finished but its worker crashed: failure.json instead of results.json.
    files['failure.json']=json.dumps(dict(job=job,returncode=-9))
    execution.sync('k1')
    assert next(r for r in client.get('/api/cloud').json() if r['id']=='k1')['status']=='failed'
    assert client.post('/api/cloud/k2/recover').status_code==422
    assert 'does not attach' in client.post('/api/cloud/k3/recover').json()['detail']
    found=client.post('/api/cloud/k1/recover').json()
    assert found=={'job':job,'steps':[15,10]}
    row=next(r for r in client.get('/api/cloud').json() if r['id']=='k1')
    assert row['checkpoints']==[15,10] and row['recovered'] and row['planned']==spec.steps
    assert client.post('/api/cloud/k1/resume',json=dict(step=12,total=30,consent=True)).status_code==422
    assert client.post('/api/cloud/k1/resume',json=dict(step=15,total=30,consent=True)).status_code==200
    assert pushed['meta']['kernel_sources']==['me/gradienttensor-k1'] and not pushed['meta']['enable_gpu']
    code=''.join(pushed['notebook']['cells'][1]['source'])
    assert f"rglob('lab/runs/{job}/job.json')" in code and 'checkpoints.verify(parent,15,spec)' in code

    files.pop(f'lab/runs/{job}/job.json')
    with pytest.raises(ValueError,match='submitted configuration'):
        execution.recover('k1')


def test_recovered_table_upgrade(tmp_path):
    # Workspaces created before the planned step count was recorded keep their rows.
    import sqlite3
    old=sqlite3.connect(tmp_path/'registry.sqlite')
    old.executescript("""CREATE TABLE recovered(id TEXT PRIMARY KEY,job TEXT NOT NULL,steps TEXT NOT NULL,
      device TEXT NOT NULL,objective TEXT NOT NULL,checked TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
      INSERT INTO recovered(id,job,steps,device,objective) VALUES ('k','j','[25]','cpu','grpo');""")
    old.close()
    row=store.connect().execute('SELECT * FROM recovered').fetchone()
    assert row['steps']=='[25]' and row['planned'] is None
