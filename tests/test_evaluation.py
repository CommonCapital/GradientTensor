import json

import pytest
from fastapi.testclient import TestClient

from gradienttensor import card, cli, evaluation, models, store, train
from gradienttensor.core import Pair, fixture


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')


def test_interval_known_values():
    # Reference values for the Wilson score interval.
    r=evaluation.interval(10,10)
    assert r['low']==pytest.approx(.7225,abs=1e-3) and r['high']==1
    r=evaluation.interval(5,10)
    assert (r['low'],r['high'])==(pytest.approx(.2366,abs=1e-3),pytest.approx(.7634,abs=1e-3))
    assert evaluation.interval(0,4)['high']==pytest.approx(.4899,abs=1e-3)


def report(before,after,rows,**extra):
    result=evaluation.compare(before,after,rows)
    acc=lambda r:r['correct']/r['n']
    return dict(dict(job='c'*32,model='distilgpt2',hardware='cpu',steps=50,seconds=1.,reload_verified=True,
        before=dict(loss=2.,accuracy=0.,predictions=[]),after=dict(loss=1.,accuracy=1.,predictions=[]),
        test_before=dict(loss=1.,accuracy=acc(result['before']),predictions=before),
        test_after=dict(loss=1.,accuracy=acc(result['after']),predictions=after),
        comparison=dict(test=result),progress=[]),**extra)


def test_regressions_and_warnings():
    rows=[Pair(prompt=f'p{i}',completion='yes' if i%2 else 'no') for i in range(4)]
    r=evaluation.compare(['no',' yes ','x','x'],['yes']*4,rows)
    assert r['improved']==[3] and r['regressed']==[0] and r['collapsed']
    assert r['examples']==[dict(prompt='p0',reference='no',before='no',after='yes')]
    summary=evaluation.summarize(report(['no','yes','x','x'],['yes']*4,rows,
        progress=[dict(step=0,loss=2.,accuracy=0.),dict(step=25,loss=.5,accuracy=1.),dict(step=50,loss=1.,accuracy=1.)]))
    text=' '.join(summary['warnings'])
    for part in ('now gets wrong','same answer','Only 4','lowest at step 25'):
        assert part in text
    clean=[Pair(prompt=f'p{i}',completion='yes' if i%2 else 'no') for i in range(60)]
    assert evaluation.summarize(report(['x']*60,[c.completion for c in clean],clean))['warnings']==[]


def test_old_reports_still_summarize():
    old=report(['a'],['b'],[Pair(prompt='p',completion='b')])
    old.pop('comparison'), old.pop('progress')
    summary=evaluation.summarize(old)
    assert summary['test']['after']['correct']==1 and summary['test']['regressed'] is None
    assert 'became wrong' not in card.render(old)


def test_card_is_inert_and_private():
    rows=[Pair(prompt='SECRET PROMPT',completion='SECRET ANSWER')]
    text=card.render(report(['SECRET ANSWER'],['WRONG'],rows,hardware='x\n# Injected <script>|`',source=dict(repo='a/b"\nlicense: mit',revision='1'*40)))
    assert 'SECRET' not in text and 'WRONG' not in text
    assert '\n# Injected' not in text and '<script>' not in text and '\nlicense: mit' not in text
    assert '1/1 (21–100%)' in text and '0/1 (0–79%)' in text


def test_run_writes_card_and_progress(tmp_path):
    spec=fixture()
    spec.steps=30
    job=cli.submit(spec)
    train.run(job)
    folder=tmp_path/'runs'/job
    saved=json.loads((folder/'report.json').read_text())
    assert [p['step'] for p in saved['progress']]==[0,25,30]
    assert saved['counts']==dict(train=80,validation=10,test=10)
    assert saved['progress'][-1]['loss']==saved['after']['loss']
    text=(folder/'adapter'/'README.md').read_text()
    assert 'Tiny GPT-2' in text and models.fingerprint(folder/'adapter')==saved['adapter']
    assert not any(r.prompt in text for r in spec.rows)
    client=TestClient(cli.application('test'))
    client.headers['Authorization']='Bearer test'
    events=[json.loads(r[0]) for r in store.connect().execute('SELECT payload FROM events WHERE job=? ORDER BY seq',(job,))]
    assert client.post('/api/history',json=dict(report=saved,events=events)).status_code==200
    result=client.get('/api/history/'+job).json()
    assert result['summary']['test']==saved['comparison']['test'] and result['summary']['progress']==saved['progress']
    assert result['summary']['verdict']==evaluation.verdict(saved['comparison']['test'])
    assert client.get(f'/api/history/{job}/card').json()['text']==text
    bad=dict(saved,job='d'*32,comparison=dict(test=dict(before='x')))
    assert client.post('/api/history',json=dict(report=bad,events=[])).status_code==422
