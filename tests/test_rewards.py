import json

import pytest
from fastapi.testclient import TestClient

from gradienttensor import card, checks, cli, evaluation, models, playground, store, train
from gradienttensor.core import QWEN, Pair, Spec, counting, quiz, sentiment, stories
from gradienttensor.rewards import Reward, label_set, parse, score
from test_qwen import resume, same_adapter, snapshot

LABELS=['negative','positive']


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')
    published=snapshot(tmp_path/'published')
    monkeypatch.setattr(models,'qwen_snapshot',lambda:published)


def parts(template,reference,candidate,**extra):
    found=score(Reward(template=template,tokens=64,**extra),reference,candidate)
    assert found['total']==pytest.approx((found['correctness']+.2*found['format'])/1.2)
    return found['correctness'],found['format']


@pytest.mark.parametrize('candidate,expected',[
    ('positive',(1,1)),(' positive\n',(1,1)),('Positive.',(1,0)),('negative',(0,1)),
    # Naming every label, or hiding the right one in a sentence, earns nothing.
    ('positive negative',(0,0)),('positive\nnegative',(0,0)),('It is positive',(0,0)),('not positive',(0,0)),('',(0,0))])
def test_label(candidate,expected):
    assert parts('label-v1','positive',candidate,labels=LABELS)==expected


@pytest.mark.parametrize('reference,candidate,expected',[
    ('B','B',(1,1)),('B','b',(1,0)),('B','(B)',(1,0)),('B','B) Paris',(1,0)),('B','A',(0,1)),
    ('(B)','(B)',(1,1)),('(B)','B',(1,0)),('(B)','(C)',(0,1)),('b','b',(1,1)),
    ('B','A or B',(0,0)),('B','ABCD',(0,0)),('B','A\nB',(0,0)),('B','B) Paris\nA) Rome',(0,0)),
    ('A','A good question',(0,0)),('B','Because',(0,0)),('B','',(0,0))])
def test_choice(reference,candidate,expected):
    assert parts('choice-v1',reference,candidate)==expected


@pytest.mark.parametrize('reference,candidate,expected',[
    ('42','6 * 7 = 42\nAnswer: 42',(1,1)),('42','Answer: 42.0',(1,1)),('42','so\n#### 42',(1,1)),
    ('42','6 * 7 = 42',(1,0)),('42','It costs $42.',(1,0)),('42','Answer: 42\nHope that helps',(1,0)),
    ('42','6 * 7 = 42\nAnswer: 41',(0,1)),('42','Answer: 42\nAnswer: 41',(0,0)),('42','42, or maybe 41',(0,0)),
    # Repeating the final line does not count as well formed, even if the last one is right.
    ('42','Answer: 41\nAnswer: 42',(1,0)),
    ('-5','10 - 5',(0,0)),('-5','10-5',(0,0)),('-5','x = -5',(1,0)),('5','10-5',(1,0)),
    ('1 + 1 = 2\n#### 1,234','Answer: 1234',(1,1)),('1234','total 1,234',(1,0)),('42','0.42',(0,0)),('42','',(0,0))])
def test_final_answer(reference,candidate,expected):
    assert parts('answer-v1',reference,candidate)==expected


def test_hostile_text_is_fast():
    import time
    start=time.monotonic()
    for text in ('1'*4096,'1,'*2048,'-'*4096,'Answer: '*512,'Answer:\n'*512,' '*4096,'('*4096,'1,111'*800,'A) '+' '*4000+'\n','é'*4096):
        for template,reference in (('answer-v1','42'),('choice-v1','B'),('label-v1','yes')):
            score(Reward(template=template,tokens=64),reference,text)
    assert time.monotonic()-start<2


@pytest.mark.parametrize('template,bad',[
    ('label-v1','two\nlines'),('label-v1','x'*101),('label-v1','.'),('choice-v1','Paris'),('choice-v1','B) Paris'),('choice-v1','7'),
    ('answer-v1','forty-two'),('answer-v1','it is 42'),('answer-v1','Answer: 1\nAnswer: 2')])
def test_references_are_checked(template,bad):
    with pytest.raises(ValueError,match='Expected'):
        parse(bad,template)


def test_labels_come_from_the_dataset():
    rows=sentiment().rows
    spec=lambda rows,**extra:Spec(model=QWEN,objective='grpo',rows=rows,reward=Reward(template='label-v1',tokens=8,**extra))
    # Labels left over from another dataset are replaced.
    job=spec(rows,labels=['old','stale'])
    assert job.reward.labels==label_set(r.completion for r in rows)
    assert Spec.model_validate_json(job.model_dump_json())==job
    with pytest.raises(ValueError,match='2 to 50'):
        spec([Pair(prompt=str(i),completion='same') for i in range(10)])
    with pytest.raises(ValueError,match='2 to 50'):
        spec([Pair(prompt=str(i),completion=f'label {i}') for i in range(51)])
    with pytest.raises(ValueError,match='one spelling'):
        spec([Pair(prompt=str(i),completion=('Yes','yes')[i%2]) for i in range(10)])


def test_older_jobs_serialize_as_before():
    assert list(counting().reward.model_dump())==['template','correctness','format','group','tokens','temperature']
    assert '"labels"' not in counting().model_dump_json()
    # Only label-v1 uses labels, so they cannot give other jobs a second hash.
    assert Reward(labels=['a','b'])==Reward()
    with pytest.raises(ValueError,match='room to reason'):
        Reward(template='answer-v1',tokens=8)


def test_example_data_is_right():
    import re
    for row in quiz():
        options=dict(re.findall(r'^([A-D])\) (\d+)$',row.prompt,re.M))
        best=(max if 'largest' in row.prompt else min)(map(int,options.values()))
        assert len(options)==4 and int(options[row.completion])==best
    for row in stories():
        boxes,each,change=map(int,re.findall(r'\d+',row.prompt))
        assert int(row.completion)==boxes*each+(change if 'buys' in row.prompt else -change)>0
    client=TestClient(cli.application('test'),headers={'Authorization':'Bearer test'})
    setup=client.get('/api/setup').json()
    for rows,template,tokens in ((setup['spec']['rows'],'label-v1',8),(setup['quiz'],'choice-v1',4),(setup['stories'],'answer-v1',192)):
        job=dict(model=QWEN,objective='grpo',rows=rows,reward=dict(template=template,tokens=tokens))
        assert client.post('/api/memory',json=job).status_code==200
    shown=client.post('/api/rewards/preview',json=dict(reward=dict(template='label-v1',tokens=8,labels=LABELS),reference='positive',candidate='negative')).json()
    assert shown==dict(correctness=0.,format=1.,total=pytest.approx(1/6))


def test_worked_references_are_not_called_unreachable():
    assert checks.lengths([5]*10,[90]*10,512,40)['unreachable']
    assert not checks.lengths([5]*10,[90]*10,512,40,final=True)['unreachable']


def test_summary_names_the_metric():
    rows=[Pair(prompt=str(i),completion=str(i)) for i in range(10)]
    right=[f'I think so.\nAnswer: {i}' for i in range(10)]
    wrong=['Answer: 99']*10
    reward=Reward(template='answer-v1',tokens=64).model_dump()
    assert evaluation.compare(right,right,rows)['after']['correct']==0
    test=evaluation.compare(right,wrong,rows,reward)
    assert (test['before']['correct'],test['after']['correct'])==(10,0)
    side=lambda p,loss:dict(loss=loss,accuracy=0.,predictions=p)
    notes=evaluation.summarize(dict(reward=reward,comparison=dict(test=test),before=side(right,1.),after=side(wrong,2.),
        test_before=side(right,1.),test_after=side(wrong,2.)))['warnings']
    assert any('Test final answer fell' in n for n in notes) and not any('loss' in n for n in notes)


def test_format_gain_is_not_called_learning():
    rows=[Pair(prompt=str(i),completion=str(i)) for i in range(40)]
    reward=Reward(template='answer-v1',tokens=64)
    loose,neat=[f'It is {i}' for i in range(40)],[f'Answer: {i}' for i in range(40)]
    scores=evaluation.reward_scores(loose,neat,rows,reward)
    assert scores==dict(n=40,before=dict(correctness=1,format=0),after=dict(correctness=1,format=1))
    side=lambda p:dict(loss=1.,accuracy=1.,predictions=p)
    base=dict(reward=reward.model_dump(),before=side(loose),after=side(neat),test_before=side(loose),test_after=side(neat),
              comparison=dict(test=evaluation.compare(loose,neat,rows,reward)))
    notes=evaluation.summarize(dict(base,reward_scores=dict(test=scores)))['warnings']
    assert any('mostly learned the format' in n for n in notes)
    better=evaluation.reward_scores(['Answer: x']*40,neat,rows,reward)
    assert not any('format' in n for n in evaluation.summarize(dict(base,reward_scores=dict(test=better)))['warnings'])


def varied(monkeypatch):
    """A random model never earns a reward, so give its text arbitrary scores and test everything around them."""
    pytest.importorskip('trl')
    from gradienttensor import grpo
    monkeypatch.setattr(grpo,'score',lambda c,r,x:dict(correctness=0.,format=1.,total=(sum(map(ord,x))%7)/6))


def test_label_run_resumes_with_its_labels(tmp_path,monkeypatch):
    varied(monkeypatch)
    rows=[Pair(prompt=f'item {i}',completion=('no','yes')[i%2]) for i in range(12)]
    job=lambda steps:Spec(model=QWEN,objective='grpo',steps=steps,rows=rows,lr=.01,reward=Reward(template='label-v1',group=2,tokens=2))
    whole=cli.submit(job(4))
    train.run(whole)
    part=cli.submit(job(2))
    train.run(part)
    child=resume(tmp_path/'runs',part,2,4)
    assert same_adapter(tmp_path/'runs',whole,child)
    assert json.loads((tmp_path/'runs'/child/'report.json').read_text())['reward']['labels']==['no','yes']


def test_final_answer_run(tmp_path,monkeypatch):
    varied(monkeypatch)
    rows=[Pair(prompt=f'{i} plus 1?',completion=f'{i} + 1 = {i+1}\n#### {i+1}') for i in range(12)]
    job=cli.submit(Spec(model=QWEN,objective='grpo',steps=2,rows=rows,lr=.01,reward=Reward(template='answer-v1',group=2,tokens=16)))
    train.run(job)
    folder=tmp_path/'runs'/job
    report=json.loads((folder/'report.json').read_text())
    assert report['data']['budget']==16 and report['data']['unreachable']['test']==0
    assert 'Test final answer' in card.render(report) and '| Well formed |' in card.render(report)
    assert report['reward_scores']['test']['n']==1
    result=playground.from_run(folder,report,playground.Request(adapters=[job],tokens=16,
        items=[playground.Item(text=rows[0].prompt,reference=rows[0].completion)]))
    assert 'reward' in result['items'][0]['outputs'][job]
