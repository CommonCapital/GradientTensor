import io
import json

import pytest
from fastapi.testclient import TestClient

from gradienttensor import card, checks, cli, evaluation, history, models, store, train
from gradienttensor.core import QWEN, Pair, Spec, counting, fixture, sentiment


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')
    monkeypatch.setenv('HF_HUB_CACHE',str(tmp_path/'hub'))


SUPPORT=[f'{q} {n}?' for q in ('How do I change my','Where can I find the','What is the','Can I cancel the')
         for n in ('email address','invoice','delivery date','subscription plan','billing country')]


def rows(prompts,answer='ok'):
    return [Pair(prompt=p,completion=answer) for p in prompts]


def near(a,b):
    return (0,1) in checks.similar((a,b,*SUPPORT))[0]


def test_similarity_rules():
    assert near('How do I reset my password?','how do I reset  my password')
    assert near('How do I reset my password?','How can I reset my password?')
    assert near('今日の天気は？','今日の天気は')
    # A shared template, another number or another operator is a different question.
    for a,b in (('How do I reset my password?','How do I delete my account?'),('What is 8 + 3?','What is 8 - 3?'),
                ('What is 8 + 3?','What is 8 + 4?'),('What is 1.5?','What is 15?'),('Is 4 even?','Is 4 odd?')):
        assert not near(a,b),(a,b)
    for spec in (sentiment(),counting(),fixture()):
        assert checks.overlap(spec.rows)['similar']==0


def test_leaks_follow_the_training_split():
    prompts=[f'topic{chr(97+i)} subject{chr(97+i)} question' for i in range(20)]
    data=Spec(rows=rows(prompts)).rows
    parts=checks.split_indices(20)
    held,trained=parts['test'][0],parts['train'][0]
    data[held]=Pair(prompt=data[trained].prompt.upper()+'!',completion='other')
    r=checks.overlap(data)
    assert r['leaks']=={'validation':0,'test':1} and r['similar']==1 and r['conflicts']==1
    assert (r['examples'][0]['first']['split'],r['examples'][0]['second']['split'])==('test','train')
    kept,_=checks.distinct(data)
    assert len(kept)==19 and checks.overlap(kept)['similar']==0
    # The refactored index split is the split that existing checkpoints were made with.
    import random
    old=[r.prompt for r in fixture().rows]
    random.Random(42).shuffle(old)
    assert [r.prompt for r in fixture().split()['test']]==old[:10]


def test_search_limit_is_reported(monkeypatch):
    monkeypatch.setattr(checks,'WORK',0)
    checks.similar.cache_clear()
    prompts=['red green blue','blue red green','green blue red','blue green red']+SUPPORT
    assert checks.similar(tuple(prompts))[1]
    checks.similar.cache_clear()


def test_lengths():
    r=checks.lengths([10,100,120],[1,20,8],128)
    assert (r['longest'],r['median'],r['over'],r['unreachable'])==(129,121.,[2],[1])
    assert sum(r['bins'])==3 and len(r['bins'])*r['width']>=129
    assert checks.lengths([500],[1],512,rollout=16)['over']==[0]


def test_api(monkeypatch):
    client=TestClient(cli.application('test'),headers={'Authorization':'Bearer test'})
    data=[r.model_dump() for r in rows(SUPPORT+[SUPPORT[0].upper()])]
    r=client.post('/api/checks',json=dict(rows=data)).json()
    assert r['similar']==1 and r['tokens']['status']=='ready' and r['tokens']['limit']==128
    kept=client.post('/api/datasets/distinct',json=dict(rows=data)).json()
    assert kept['removed']==1 and len(kept['rows'])==20
    same=[dict(prompt='hello there'+'!'*i,completion='a') for i in range(12)]
    assert 'Only 1 prompts' in client.post('/api/datasets/distinct',json=dict(rows=same)).json()['detail']
    # A tokenizer is fetched only on request, for pinned models only, and then used offline.
    assert client.post('/api/checks',json=dict(rows=data,model=QWEN)).json()['tokens']=={'status':'download'}
    from tokenizers import Tokenizer, models as tm, pre_tokenizers
    byte=Tokenizer(tm.BPE(vocab={s:i for i,s in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))},merges=[]))
    byte.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    asked=[]
    monkeypatch.setattr('urllib.request.urlopen',lambda url,timeout:asked.append(url) or io.BytesIO(byte.to_str().encode()))
    for bad in ('../x','demo','a'*64):
        assert client.post('/api/tokenizer',json=dict(model=bad)).status_code==422
    assert not asked and client.post('/api/tokenizer',json=dict(model=QWEN)).status_code==200
    assert asked==[f'https://huggingface.co/{models.QWEN_REPO}/resolve/{models.QWEN_REVISION}/tokenizer.json']
    size=client.post('/api/checks',json=dict(rows=data,model=QWEN)).json()['tokens']
    assert size['longest']==max(len((models.QWEN_CHAT[0]+d['prompt']+models.QWEN_CHAT[1]+d['completion']).encode())+1 for d in data)
    assert len(asked)==1


def test_run_records_checks():
    parts=checks.split_indices(20)
    data=[Pair(prompt=f'word{chr(97+i)} item{chr(97+i)}',completion='yes') for i in range(20)]
    data[parts['test'][0]]=Pair(prompt=data[parts['train'][0]].prompt+'?',completion='an answer over twelve tokens')
    spec=Spec(rows=data,steps=2)
    job=cli.submit(spec)
    train.run(job)
    report=history.read(job)['report']
    d=report['data']
    assert d['leaks']=={'validation':0,'test':1} and d['unreachable']=={'validation':0,'test':1}
    # The studio's count and the worker's count are the same.
    shown=checks.run(checks.Check(rows=spec.rows))['tokens']
    assert (shown['longest'],shown['median'],shown['limit'])==(d['longest'],d['median'],d['limit'])
    text=' '.join(evaluation.summarize(report)['warnings'])
    assert '1 of 2 test examples closely match' in text and 'cannot match' in text
    assert 'closely match' in card.render(report) and 'worda' not in card.render(report)
    payload=json.loads(json.dumps(history.read(job)))
    payload['report']['data']['longest']='<b>'
    with pytest.raises(ValueError):
        history.Result.model_validate(payload)
