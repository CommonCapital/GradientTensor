import json

import pytest
from fastapi.testclient import TestClient

from gradienttensor import card, checks, cli, history, models, playground, store, train
from gradienttensor.core import QWEN, Pair, Spec, Turn, transcript
from gradienttensor.datasets import Upload, inspect, parquet
from gradienttensor.rewards import Reward
from test_qwen import resume, same_adapter, snapshot


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setenv('GT_DEVICE','cpu')
    monkeypatch.setenv('HF_HUB_CACHE',str(tmp_path/'hub'))
    published=snapshot(tmp_path/'published')
    monkeypatch.setattr(models,'qwen_snapshot',lambda:published)


def client():
    return TestClient(cli.application('test'),headers={'Authorization':'Bearer test'})


def talk(i,system=True):
    return ([dict(role='system',content='Be brief.')] if system else [])+[
        dict(role='user',content=f'item {i}'),dict(role='assistant',content=f'noted {i}'),
        dict(role='user',content='next?'),dict(role='assistant',content=str(i+1))]


def pairs(n=12):
    return [Pair(history=talk(i)[:-2],prompt='next?',completion=str(i+1)) for i in range(n)]


def upload(rows,**extra):
    return Upload(format='jsonl',text='\n'.join(json.dumps(r) for r in rows),**extra)


def test_single_questions_serialize_as_before():
    assert Pair(prompt='a',completion='b').model_dump_json()=='{"prompt":"a","completion":"b"}'
    assert Pair(prompt='a',completion='b',history=[]).model_dump()==dict(prompt='a',completion='b')
    row=pairs()[0]
    assert Pair.model_validate_json(row.model_dump_json())==row and len(row.history)==3


def test_message_order():
    turn=lambda role:dict(role=role,content='x')
    for good in ([],['system'],['user','assistant'],['system','user','assistant']):
        Pair(prompt='a',completion='b',history=[turn(r) for r in good])
    for bad in (['user'],['assistant','user'],['user','user'],['user','system'],['user','assistant','system'],['tool']):
        with pytest.raises(ValueError):
            Pair(prompt='a',completion='b',history=[turn(r) for r in bad])


def test_conversations_differ_by_their_context():
    # Every last question is the same; only the earlier messages tell the examples apart.
    assert len(Spec(model=QWEN,rows=pairs()).rows)==12
    with pytest.raises(ValueError,match='Conflicting'):
        Spec(model=QWEN,rows=pairs()+[Pair(history=talk(0)[:-2],prompt='next?',completion='other')])
    with pytest.raises(ValueError,match='chat model'):
        Spec(model='distilgpt2',rows=pairs())
    words=['apple','boat','cloud','drum','eagle','forest','garden','hammer','island','jacket','kettle','lemon']
    rows=[Pair(history=[Turn(role='user',content=w+' story'),Turn(role='assistant',content='told '+w)],prompt='thanks',completion='ok') for w in words]
    assert checks.overlap(rows)['similar']==0
    rows[1]=Pair(history=[Turn(role='user',content='Apple story!'),Turn(role='assistant',content='told apple')],prompt='Thanks',completion='ok')
    assert checks.overlap(rows)['similar']==1


def test_import_formats():
    openai=[dict(id=i,messages=talk(i)) for i in range(12)]
    first=inspect(upload(openai))
    assert first['chat']==['messages'] and first['count']==12
    a=inspect(upload(openai,messages='messages'))
    assert a['rows']==pairs() and (a['duplicates'],a['skipped'])==(0,0)
    names=dict(system='system',user='human',assistant='gpt')
    sharegpt=[dict(conversations=[{'from':names[m['role']],'value':m['content']} for m in talk(i)]) for i in range(12)]
    assert inspect(upload(sharegpt))['chat']==['conversations']
    assert inspect(upload(sharegpt,messages='conversations'))['rows']==pairs()
    text='messages\n'+''.join('"'+json.dumps(talk(i)).replace('"','""')+'"\n' for i in range(12))
    assert inspect(Upload(format='csv',text=text,messages='messages'))['rows']==pairs()
    # One question and one answer is an ordinary example that any model can train on.
    short=[dict(messages=talk(i,False)[:2]) for i in range(12)]
    rows=inspect(upload(short,messages='messages'))['rows']
    assert rows[0]==Pair(prompt='item 0',completion='noted 0')
    Spec(model='demo',rows=rows)


def test_unusable_records():
    good=[dict(messages=talk(i)) for i in range(12)]
    bad=[dict(messages=talk(20)[:-1]),dict(messages=talk(21)[1:2]+talk(21)[1:]),dict(messages=None),
         dict(messages=[dict(role='tool',content='x')]),dict(messages=talk(22)[:-1]+[dict(role='assistant',content='x',tool_calls=[{}])]),
         dict(messages=talk(23)[:-1]+[dict(role='assistant',content=[dict(type='text',text='x')])]),
         dict(messages=talk(24)[:-1]+[dict(role='assistant',content='  ')]),
         dict(messages=talk(0)[:-1]+[dict(role='assistant',content='different')])]
    for record in bad:
        with pytest.raises(ValueError,match='Record 13|Conflicting'):
            inspect(upload(good+[record],messages='messages'))
    r=inspect(upload(good+bad+good[:1],messages='messages',skip=True))
    assert r['rows']==pairs() and (r['duplicates'],r['skipped'])==(1,8)
    assert r['problems'][0].startswith('Record 13, ')
    with pytest.raises(ValueError,match='records were skipped. First: Record 1'):
        inspect(upload(bad*2,messages='messages',skip=True))
    for wrong in (dict(messages='nope'),dict(messages='messages',prompt='messages')):
        with pytest.raises(ValueError):
            inspect(upload(good,**wrong))


def test_parquet(tmp_path):
    pa=pytest.importorskip('pyarrow')
    import datetime
    import io
    import pyarrow.parquet as pq
    def file(table,**options):
        out=io.BytesIO()
        pq.write_table(table,out,**options)
        return out.getvalue()
    body=file(pa.table(dict(messages=[talk(i) for i in range(12)],
        image=[dict(bytes=b'\xff',path='a')]*12,day=[datetime.date(2026,1,1)]*12,
        note=pa.array(['line\r\nbreak\u2028']*12).dictionary_encode())))
    c=client()
    r=c.post('/api/datasets/parquet',content=body).json()
    assert r['dropped']==['image'] and r['total']==12
    columns=c.post('/api/datasets',json=dict(format='jsonl',text=r['text'])).json()
    assert columns==dict(columns=['messages','day','note'],count=12,chat=['messages'])
    got=c.post('/api/datasets',json=dict(format='jsonl',text=r['text'],messages='messages')).json()
    assert [Pair.model_validate(x) for x in got['rows']]==pairs()
    shown=c.post('/api/manifest',json=dict(rows=got['rows'])).json()
    assert shown['conversations']==12 and shown['counts']=={'train':10,'validation':1,'test':1}
    long=parquet(file(pa.table(dict(q=[str(i) for i in range(5300)],a=['x']*5300)),row_group_size=700))
    assert long['total']==5300 and [json.loads(x)['q'] for x in long['text'].split('\n')]==[str(i) for i in range(5000)]
    for damaged in (b'',b'PAR1',body[:-9],b'PAR1'+body[40:]):
        assert c.post('/api/datasets/parquet',content=damaged).status_code==422


def test_labels_cover_every_reply(tmp_path):
    folder=tmp_path/'run'
    folder.mkdir()
    _,tok=models.qwen(folder,False)
    row=Pair(history=talk(3)[:-2],prompt='next?',completion='4')
    ids,labels,n=train.encode(tok,row,512,QWEN)
    assert tok.decode(ids[:n])==models.render(tok,QWEN,'sft','next?',row.history)
    assert tok.decode([x for x in labels if x!=-100])=='noted 3<|im_end|>4<|im_end|>'
    assert all(y in (-100,x) for x,y in zip(ids,labels,strict=True))
    # A user who writes the assistant's words is not a training target.
    row=Pair(history=[Turn(role='user',content='same'),Turn(role='assistant',content='same')],prompt='same',completion='z')
    ids,labels,n=train.encode(tok,row,512,QWEN)
    assert tok.decode([x for x in labels if x!=-100])=='same<|im_end|>z<|im_end|>'
    # The studio counts tokens from its own copy of the chat format.
    assert models.qwen_text('next?',talk_turns(3))==models.render(tok,QWEN,'sft','next?',talk_turns(3))
    with pytest.raises(ValueError,match='chat model'):
        models.render(tok,'demo','sft','x',talk_turns(3))


def talk_turns(i):
    return [Turn(**m) for m in talk(i)[:-2]]


def test_train_resume_and_playground(tmp_path,monkeypatch):
    root=tmp_path/'runs'
    spec=lambda steps:Spec(model=QWEN,steps=steps,lr=.01,rank=4,seed=7,rows=pairs())
    jobs=[cli.submit(spec(3))]
    train.run(jobs[0])
    child=resume(root,jobs[0],3,6)
    control=cli.submit(spec(6))
    train.run(control)
    assert same_adapter(root,child,control)
    report=history.read(control)['report']
    assert report['conversations']==12 and report['reload_verified']
    text=card.render(report)
    assert '12 examples have earlier messages' in text and 'noted' not in text
    # The held-out conversation goes through the playground unchanged.
    c=client()
    held=c.get(f'/api/playground/{control}/prompts').json()['items']
    expected=spec(6).split()['test']
    assert held==[dict(text=r.prompt,reference=r.completion,history=[t.model_dump() for t in r.history]) for r in expected]
    monkeypatch.setattr('torch.cuda.is_available',lambda:False)
    result=playground.from_run(root/control,report,playground.Request(adapters=[control],tokens=12,items=held))
    assert [i['outputs'][control]['text'] for i in result['items']]==report['test_after']['predictions']
    assert result['items'][0]['history']==held[0]['history']
    # Studio and worker count the same tokens.
    monkeypatch.setattr(checks,'tokenizer_file',lambda m:tmp_path/'published'/'tokenizer.json')
    size=checks.run(checks.Check(rows=pairs(),model=QWEN))['tokens']
    assert (size['median'],size['longest'])==(report['data']['median'],report['data']['longest'])
    assert checks.run(checks.Check(rows=pairs(),model='demo'))['tokens']==dict(status='chat')


def test_grpo_uses_the_context(monkeypatch):
    pytest.importorskip('trl')
    from gradienttensor import grpo
    monkeypatch.setattr(grpo,'score',lambda c,r,x:dict(correctness=0.,format=1.,total=(sum(map(ord,x))%7)/6))
    seen=[]
    real=grpo.render
    monkeypatch.setattr(grpo,'render',lambda *a:seen.append(real(*a)) or seen[-1])
    job=cli.submit(Spec(model=QWEN,steps=2,rows=pairs(),objective='grpo',reward=Reward(group=2,tokens=2,temperature=1.)))
    train.run(job)
    assert len(seen)==10 and all('<|im_start|>system\nBe brief.' in s and '<|im_start|>assistant\nnoted' in s for s in seen)


def test_playground_rejects_context_for_plain_models():
    item=playground.Item(text='x',history=talk_turns(1))
    playground.check_history([item],QWEN)
    with pytest.raises(ValueError,match='chat model'):
        playground.check_history([item],'distilgpt2')
    assert transcript(item.history,'x')=='System: Be brief.\nUser: item 1\nAssistant: noted 1\nUser: x'
