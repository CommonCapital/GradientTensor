import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from gradienttensor import cli, commands, evaluation, execution, models, store, train
from gradienttensor.core import digest, sentiment

PROJECT=Path(commands.__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    home=tmp_path/'lab'
    for module in (cli,store,models,train):
        monkeypatch.setattr(module,'ROOT',home)
    # Workers are separate processes, started from whatever folder the caller is in.
    monkeypatch.setenv('GT_HOME',str(home))
    monkeypatch.setenv('PYTHONPATH',str(PROJECT))
    monkeypatch.delenv('GT_MAX_KAGGLE_RUNS',raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def run(capsys):
    def call(*args,code=0):
        found=0
        try:
            commands.main([str(a) for a in args])
        except SystemExit as exc:
            found=exc.code
        text=capsys.readouterr().out
        assert found==code,text
        return json.loads(text)
    return call


def fails(run,name,*args,code=1):
    error=run(*args,code=code)['error']
    assert error['code']==name,error
    return error


DEMO=('--set','model=demo','--set','lr=0.01')


def test_job_file_equals_the_studio_job(run,tmp_path):
    run('init','sft-labels','a')
    seen=run('check','a/job.json')
    assert seen['ready'] and seen['data']['rows']==100
    assert seen['config_hash']==digest(sentiment().model_dump_json().encode())
    # A job saved by the studio holds its rows and works too.
    (tmp_path/'studio.json').write_text(sentiment().model_dump_json())
    assert run('check','studio.json')['config_hash']==seen['config_hash']
    assert run('check','a/job.json','--set','lr=0.001')['job']['lr']==.001
    fails(run,'exists','init','sft-labels','a')


@pytest.mark.parametrize('template',list(commands.STARTERS))
def test_starters_are_valid(run,template):
    run('init',template,'x')
    seen=run('check','x/job.json')
    assert seen['ready'] and seen['job']['objective']==template[:4].rstrip('-')


def test_data_mapping(run,tmp_path):
    base=dict(model='demo',steps=5)
    def job(name,text,**data):
        (tmp_path/name).write_text(text)
        (tmp_path/'job.json').write_text(json.dumps(dict(base,data=dict(path=name,**data))))
    job('d.csv','q,a\n'+''.join(f'item {i},yes\n' for i in range(12)))
    assert fails(run,'bad_data','check','job.json')['columns']==['q','a']
    job('d.csv','q,a\n'+''.join(f'item {i},yes\n' for i in range(12)),prompt='q',completion='a')
    assert run('check','job.json')['data']['rows']==12
    talk=lambda i:json.dumps(dict(chat=[dict(role='user',content=f'q {i}'),dict(role='assistant',content='a')]))
    job('d.jsonl','\n'.join(map(talk,range(12))))
    assert run('check','job.json')['data']['rows']==12
    job('d.csv','q,a\n',promt='q')
    fails(run,'bad_job','check','job.json')
    job('d.txt','x')
    fails(run,'bad_data','check','job.json')


def test_errors_are_json(run,tmp_path):
    fails(run,'no_job','check','missing.json')
    fails(run,'usage','train','x.json',code=2)
    fails(run,'usage','wait','abcd','--timeout','0',code=2)
    (tmp_path/'bad.json').write_text('{')
    fails(run,'bad_job','check','bad.json')
    run('init','sft-labels','a')
    problems=fails(run,'bad_job','check','a/job.json','--set','lr=high','--set','color=red')['problems']
    assert any(p.startswith('lr: ') for p in problems) and any(p.startswith('color: ') for p in problems)
    fails(run,'bad_change','check','a/job.json','--set','reward.group=2')
    fails(run,'bad_id','status','x')
    fails(run,'unknown_run','status','abcdef')
    # Problems found by the checks also stop training, before anything is created.
    rows=[dict(prompt=f'{i} '+'long '*60,completion='x') for i in range(12)]
    (tmp_path/'long.json').write_text(json.dumps(dict(model='demo',rows=rows)))
    assert run('check','long.json',code=1)['problems'][0]['code']=='too_long'
    fails(run,'not_ready','train','long.json','--on','local')
    assert run('runs')['runs']==[]


def test_whole_workflow(run,tmp_path):
    run('init','sft-labels','a')
    first=run('train','a/job.json',*DEMO,'--set','steps=30','--on','local','--device','cpu')
    assert first['on']=='local' and 'wait' in first['next']
    short=first['run'][:8]
    assert run('wait',short,'--timeout','90')['status']=='completed'
    seen=run('report',short,'--examples','2')
    assert seen['adapter_reload_verified'] and len(seen['answers'])==2 and seen['test']['before']['n']==10
    assert seen['verdict']['result']=='unclear' and seen['progress'][-1][0]==30
    second=run('resume',short,'--step','25','--total','40','--wait','90')
    assert second['status']=='completed' and second['resumed_from']==25
    ranked=run('compare',short,second['run'])
    assert ranked['ranked_by']=='validation' and len(ranked['runs'])==2 and all('test' not in r for r in ranked['runs'])
    assert all('test' in r for r in run('compare',short,second['run'],'--test')['runs'])
    asked=run('ask',short,'--held-out','2','--tokens','4')
    assert set(asked['items'][0]['answers'])=={'base',first['run']}
    assert run('export',short,'-o','a.zip')['bytes']==(tmp_path/'a.zip').stat().st_size
    fails(run,'exists','export',short,'-o','a.zip')
    fails(run,'finished','cancel',short)
    assert [r['run'] for r in run('runs')['runs']]==[second['run'],first['run']]
    # Another dataset gives another split, so a ranking would mean nothing.
    other=run('train','a/job.json',*DEMO,'--set','steps=5','--set','data.skip=true','--on','local','--device','cpu','--wait','90')
    assert other['status']=='completed'
    rows=sentiment().rows[:50]
    (tmp_path/'half.json').write_text(json.dumps(dict(model='demo',steps=5,rows=[r.model_dump() for r in rows])))
    half=run('train','half.json','--on','local','--device','cpu','--wait','90')
    fails(run,'different_data','compare',short,half['run'])


def test_kaggle_needs_approval_and_has_a_limit(run,tmp_path,monkeypatch):
    sent=[]
    monkeypatch.setattr(execution,'notebook',lambda spec:{})
    monkeypatch.setattr(execution,'upload',lambda owner,key,gpu,notebook,source:sent.append((owner,gpu)) or f'{owner}/gradienttensor-{key}')
    monkeypatch.setattr(execution,'remote_status',lambda ref:'running')
    monkeypatch.setenv('GT_MAX_KAGGLE_RUNS','2')
    run('init','sft-labels','a')
    job=('train','a/job.json','--on','kaggle')
    error=fails(run,'needs_approval',*job)
    assert '100 examples' in error['message'] and not sent
    fails(run,'no_owner',*job,'--accept-upload')
    first=run(*job,'--accept-upload','--owner','someone')
    run(*job,'--accept-upload','--accelerator','cpu')
    assert sent==[('someone',True),('someone',False)]
    fails(run,'limit',*job,'--accept-upload')
    assert len(sent)==2
    assert run('status',first['run'])['status']=='running'
    fails(run,'not_finished','report',first['run'])
    fails(run,'not_local','cancel',first['run'])
    # A failed request to Kaggle does not mean that the run failed.
    def broken(ref):
        raise ValueError('Kaggle request failed')
    monkeypatch.setattr(execution,'remote_status',broken)
    with store.connect() as db:
        db.execute('UPDATE cloud SET checked=0')
    seen=run('wait',first['run'],'--timeout','1')
    assert not seen['done'] and 'wait' in seen['next']


def test_tokenizer_is_fetched_once_and_only_on_request(run,monkeypatch):
    from gradienttensor import checks
    asked,found=[],[]
    monkeypatch.setattr(checks,'tokenizer_file',lambda model:found[0] if found else None)
    monkeypatch.setattr(checks,'fetch',lambda model:asked.append(model))
    run('init','grpo-choice','a')
    assert 'fetch-tokenizer' in run('check','a/job.json')['warnings'][0] and not asked
    run('check','a/job.json','--fetch-tokenizer')
    run('check','a/job.json','--fetch-tokenizer','--set','model=demo','--set','reward.tokens=2')
    assert asked==['qwen2.5-0.5b']


def test_batching_is_suggested_for_short_examples(run,monkeypatch):
    from gradienttensor import checks
    real=checks.run
    def lengths(median):
        def found(check):
            out=real(check)
            return dict(out,tokens=dict(out['tokens'],status='ready',over=0,unreachable=0,limit=512,median=median,longest=median))
        monkeypatch.setattr(checks,'run',found)
    run('init','sft-labels','a')
    advised=lambda *change:any('batching' in w for w in run('check','a/job.json',*change)['warnings'])
    lengths(80)
    assert advised('--set','accumulation=4')
    assert not advised() and not advised('--set','accumulation=4','--set','batching=true')
    lengths(300)
    assert not advised('--set','accumulation=4')


def test_score(run):
    run('init','grpo-reasoning','a')
    seen=run('score','a/job.json','--reference','42','--candidate','Answer: 42','--candidate','41')
    assert [s['correctness'] for s in seen['scores']]==[1,0]
    run('init','sft-labels','b')
    fails(run,'no_reward','score','b/job.json','--candidate','x')


def test_flat_rewards_are_pointed_out(run,tmp_path):
    job='a'*32
    folder=store.ROOT/'runs'/job
    folder.mkdir(parents=True)
    (folder/'job.json').write_text('{"steps":20}')
    (folder/'worker.log').write_text("start\n{'loss': 0.0}\nValueError: stop\nException ignored in: <x>\nnoise\n")
    with store.connect() as db:
        db.execute("INSERT INTO jobs VALUES (?,'failed','stop')",(job,))
    for i in range(12):
        store.event(store.connect(),job,reward=0.,correctness=0.,flat=True,invalid=4,rollouts=4)
    seen=run('status','aaaa')
    assert seen['rollouts']['no_signal']==12 and 'not learning' in seen['warning']
    assert seen['log']==['start','ValueError: stop']


def test_verdict():
    side=lambda c,n=30:evaluation.interval(c,n)
    def of(before,after,up,down):
        return evaluation.verdict(dict(before=side(before),after=side(after),improved=up,regressed=down))
    assert of(0,30,list(range(30)),[])['result']=='improved'
    # Six examples flipped one way is the smallest count that rules out chance at 5%.
    assert of(10,16,list(range(6)),[])==dict(result='improved',p=.0312)
    assert of(10,15,list(range(5)),[])['result']=='unclear'
    assert of(16,10,[],list(range(6)))['result']=='worse'
    assert of(10,10,[],[])==dict(result='unclear',p=1.)
    assert of(0,30,None,None)==dict(result='improved',p=None)
    assert of(10,14,None,None)['result']=='unclear'


def test_output_stays_valid_and_short():
    value=dict(a=[[1,2.5,None]]*30,b=dict(c='x "quoted"\n'*20,d={}),e=[],f=True)
    assert json.loads(commands.compact(value))==value
    assert len(commands.compact(value))<len(json.dumps(value,indent=1))


def test_starts_without_torch_from_any_folder(tmp_path):
    code='import sys,gradienttensor.commands;print([m for m in ("torch","transformers") if m in sys.modules])'
    assert subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,cwd=tmp_path,check=True).stdout.strip()=='[]'
    assert execution.TEMPLATE.is_absolute()


def test_guide_matches_the_commands():
    path=PROJECT/'gradienttensor'/'guide.md'
    if not path.is_file():
        pytest.skip('The Kaggle notebook carries only Python files')
    text=path.read_text()
    named=re.findall(r'^gradienttensor ([^#\n]+)',text,re.M)+re.findall(r'`gradienttensor ([^`]+)`',text)
    assert len(named)>10
    import shlex
    for line in named:
        commands.parser().parse_args(shlex.split(line))
    for name in set(re.findall(r'`(ask|recover|resume|wait) RUN([^`]*)`',text)):
        commands.parser().parse_args([name[0],'RUN',*shlex.split(name[1].replace('STEPS','50'))])


def test_an_installed_package_uses_its_own_copies(tmp_path, monkeypatch):
    here = execution.PROJECT
    assert execution.shipped('kaggle/GradientTensor.ipynb','GradientTensor.ipynb').name=='GradientTensor.ipynb'
    monkeypatch.setattr(execution,'PROJECT',tmp_path)
    assert execution.shipped('apps/web/dist','studio')==here/'gradienttensor'/'bundled'/'studio'
    (tmp_path/'apps'/'web'/'dist').mkdir(parents=True)
    assert execution.shipped('apps/web/dist','studio')==tmp_path/'apps'/'web'/'dist'
