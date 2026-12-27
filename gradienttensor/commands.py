"""The command line, built for scripts and AI agents as much as for people.

Every command except `serve` and `guide` prints exactly one JSON object. Failures print {"error": {...}} with a
code, a message and usually a fix, and exit with 1 (2 for a mistyped command). Training never runs in this process.
"""
import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from pydantic import ValidationError

from . import card, checkpoints, checks, datasets, evaluation, execution, history, local, play_service, store
from .core import BUILTIN, QWEN, REINFORCE, Spec, chat, counting, decoder, digest, hosted, outside, quiz, sentiment, stories
from .memory import T4_BYTES, estimate, refuse, tight
from .rewards import Reward, parse, score

DONE = ('completed','complete','failed','cancelled','error')
KAGGLE_LIMIT = 10  # Submissions per 24 hours from the command line, unless GT_MAX_KAGGLE_RUNS says otherwise.
JOB_BYTES = 40_000_000


class Problem(ValueError):
    def __init__(self,code,message,fix=None,**details):
        super().__init__(message)
        self.payload=dict(code=code,message=message,**(dict(fix=fix) if fix else {}),**details)


# Job files --------------------------------------------------------------------------------------

def explain(exc):
    """Pydantic errors as short lines that name the field."""
    lines=[]
    for e in exc.errors()[:5]:
        where='.'.join(str(x) for x in e['loc'])
        text=e['msg'].removeprefix('Value error, ')
        lines.append(f'{where}: {text}' if where else text)
    return lines


def read_data(data,folder):
    if not isinstance(data,dict) or not isinstance(data.get('path'),str):
        raise Problem('bad_job','data needs a path','Use {"path": "data.jsonl", "prompt": "question", "completion": "answer"}')
    unknown=set(data)-{'path','prompt','completion','messages','skip'}
    if unknown:
        raise Problem('bad_job','Unknown data settings: '+', '.join(sorted(unknown)),'Use path, prompt, completion, messages and skip')
    path=(folder/Path(data['path']).expanduser()).resolve()
    if not path.is_file():
        raise Problem('no_data',f'No data file at {path}','The path is relative to the job file')
    kind=path.suffix.lower().lstrip('.')
    if kind not in ('csv','jsonl','parquet'):
        raise Problem('bad_data',f'Unsupported data file: {path.name}','Use .csv, .jsonl or .parquet')
    if path.stat().st_size>(datasets.MAX_PARQUET if kind=='parquet' else datasets.MAX_TEXT):
        raise Problem('bad_data','The data file is too large','CSV and JSONL may have 20 MB, Parquet 100 MB, with up to 5,000 records')
    if kind=='parquet':
        text,kind=datasets.parquet(path.read_bytes())['text'],'jsonl'
    else:
        text=path.read_text(encoding='utf-8')
    mapping={k:data[k] for k in ('prompt','completion','messages') if data.get(k)}
    if not mapping:
        found=datasets.inspect(datasets.Upload(format=kind,text=text))
        if {'prompt','completion'}<=set(found['columns']):
            mapping=dict(prompt='prompt',completion='completion')
        elif len(found['chat'])==1:
            mapping=dict(messages=found['chat'][0])
        else:
            raise Problem('bad_data','Choose the data columns','Set data.prompt and data.completion, or data.messages for conversations',
                          columns=found['columns'])
    return datasets.inspect(datasets.Upload(format=kind,text=text,skip=data.get('skip',False),**mapping))


def load(path,changes=()):
    """A job file: the settings of core.Spec, with `data` naming a file or `rows` holding the examples."""
    path=Path(path).expanduser()
    if not path.is_file():
        raise Problem('no_job',f'No job file at {path}','Create one with: gradienttensor init sft-labels my-run')
    if path.stat().st_size>JOB_BYTES:
        raise Problem('bad_job','The job file is too large','Keep examples in a separate file and name it in data.path')
    try:
        job=json.loads(path.read_text(encoding='utf-8'))
    except ValueError as exc:
        raise Problem('bad_job',f'{path.name} is not valid JSON: {exc}') from exc
    if not isinstance(job,dict) or ('data' in job)==('rows' in job):
        raise Problem('bad_job','A job file is an object with either data or rows')
    for change in changes:
        name,sep,value=change.partition('=')
        target,*rest=name.split('.')
        if not sep or not target or len(rest)>1:
            raise Problem('bad_change',f'Cannot read --set {change}','Use --set lr=0.0005 or --set reward.group=4')
        try:
            value=json.loads(value)
        except ValueError:
            pass  # Plain text such as grpo.
        if rest:
            if not isinstance(job.get(target),dict):
                raise Problem('bad_change',f'This job has no {target} settings')
            job[target][rest[0]]=value
        else:
            job[target]=value
    found=dict(duplicates=0,skipped=0,problems=[])
    if 'data' in job:
        found=read_data(job.pop('data'),path.parent)
        job['rows']=[r.model_dump() for r in found.pop('rows')]
    return Spec.model_validate(job),found


def short(spec):
    return dict(spec.model_dump(exclude={'rows','reward'}),
                **(dict(reward=spec.reward.model_dump(exclude={'labels'})) if spec.reward else {}))


def examine(spec,found):
    """Everything that can be known before training. `problems` stop a run; `warnings` do not."""
    problems,warnings=[],[]
    final=bool(spec.reward) and spec.reward.template=='answer-v1'
    seen=checks.run(checks.Check(rows=spec.rows,model=spec.model,objective=spec.objective,
                                 tokens=spec.reward.tokens if spec.reward else None,final=final))
    counts={k:len(v) for k,v in spec.split().items()}
    tokens=seen['tokens']
    if tokens['status']=='ready' and tokens['over']:
        problems.append(dict(code='too_long',message=f'{tokens["over"]} examples exceed the {tokens["limit"]}-token limit, answers included',
            fix='Shorten or remove them'+(', or lower reward.tokens' if spec.reward else ''),starts=tokens['too_long']))
    elif tokens['status']!='ready':
        warnings.append('Token lengths are not checked yet. '+('Run check with --fetch-tokenizer to download the tokenizer (2-11 MB).'
            if tokens['status']=='download' else 'Install the tokenizers package.'))
    if tokens['status']=='ready' and tokens['unreachable']:
        warnings.append(f'{tokens["unreachable"]} scored answers are longer than the {tokens["budget"]} tokens generated for scoring, so they can never match.')
    if seen['leaks']['test'] or seen['leaks']['validation']:
        warnings.append(f'{seen["leaks"]["test"]} test and {seen["leaks"]["validation"]} validation examples closely match a training prompt. Scores may show memory, not learning.')
    if seen['conflicts']:
        warnings.append(f'{seen["conflicts"]} similar pairs have different answers. Check which is right.')
    if counts['test']<30:
        warnings.append(f'Only {counts["test"]} test examples, so only large changes can be confirmed. 300 rows give 30.')
    if found['skipped']:
        warnings.append(f'{found["skipped"]} records were left out.')
    if spec.objective=='sft' and spec.accumulation>1 and not spec.batching and tokens.get('median') and 2*tokens['median']<=tokens['limit']:
        warnings.append('Most examples are short enough to compute together. Setting batching to true can save time; updates stay the same apart from rounding and dropout.')
    memory=estimate(spec)
    planned=memory and memory['planned_bytes']
    if planned and spec.reward and tight(planned,T4_BYTES):
        planned=memory['reduced_bytes']  # The worker recomputes activations in this case.
    if memory and memory['base_bytes']>T4_BYTES:
        try:
            refuse(spec)
        except ValueError as exc:
            warnings.append(f'{exc}.')
    elif planned and planned>T4_BYTES:
        warnings.append('The cautious memory estimate exceeds a 15 GB T4. If the run stops for memory, lower reward.group or use a smaller model.'
                        if spec.reward else 'The cautious memory estimate exceeds a 15 GB T4. QLoRA or a smaller model needs less.')
    return dict(ready=not problems,problems=problems,warnings=warnings,
        config_hash=digest(spec.model_dump_json().encode()),job=short(spec),
        data=dict(rows=len(spec.rows),**counts,conversations=sum(bool(r.history) for r in spec.rows),duplicates=found['duplicates'],
                  skipped=found['skipped'],skip_reasons=found['problems'],similar=seen['similar']),
        tokens={k:tokens[k] for k in ('status','median','longest','limit','budget') if k in tokens},
        passes=round(spec.steps*spec.accumulation/counts['train'],2),
        memory_mib={k.removesuffix('_bytes'):round(v/2**20) for k,v in memory.items() if k.endswith('_bytes')} if memory else None)


# Runs -------------------------------------------------------------------------------------------

def find(key):
    """Any run, by its ID or a unique start of it."""
    if not re.fullmatch('[0-9a-f]{4,32}',key):
        raise Problem('bad_id','Use at least the first four characters of a run ID','List them with: gradienttensor runs')
    with store.connect() as db:
        store.recover_abandoned(db)
        like=key+'%'
        cloud=[dict(r) for r in db.execute('SELECT * FROM cloud WHERE id LIKE ? OR report LIKE ?',(like,like))]
        jobs=[dict(r) for r in db.execute('SELECT * FROM jobs WHERE id LIKE ?',(like,))]
        known={r['report'] for r in cloud}|{r['id'] for r in jobs}
        reports=[r['id'] for r in db.execute('SELECT id FROM history WHERE id LIKE ?',(like,)) if r['id'] not in known]
        sessions=[r['id'] for r in db.execute('SELECT id FROM sessions WHERE id LIKE ?',(like,))]
    found=([dict(kind='kaggle',id=r['id'],status=r['status'],report=r['report'],ref=r['ref']) for r in cloud]
           +[dict(kind='local',id=r['id'],status=r['status'],detail=r['detail'],
                  report=r['id'] if r['status']=='completed' else None) for r in jobs]
           +[dict(kind='report',id=k,status='completed',report=k) for k in reports]
           +[dict(kind='session',id=k,status=None,report=None) for k in sessions])
    if len(found)!=1:
        raise Problem('unknown_run' if not found else 'ambiguous_id',
                      f'{"No run" if not found else "More than one run"} starts with {key}','List them with: gradienttensor runs')
    return found[0]


def events(job):
    with store.connect() as db:
        return [json.loads(r[0]) for r in db.execute('SELECT payload FROM events WHERE job=? ORDER BY seq',(job,))]


def tail(job,lines):
    """The end of the worker log, without per-step metric dumps and interpreter shutdown noise."""
    path=store.ROOT/'runs'/job/'worker.log'
    if not path.is_file():
        return []
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-200_000))
        text=f.read().decode(errors='replace')
    kept=[l.split('\r')[-1][:500] for l in text.split('Exception ignored in:')[0].splitlines()]
    return [l for l in kept if l.strip() and "{'" not in l[:2]][-lines:]


def link(ref):
    return 'https://www.kaggle.com/code/'+ref


def status(run):
    if run['kind']=='session':
        s=play_service.session(run['id'])
        return dict(run=s['id'],kind='session',on=s['location'],status=s['status'],done=s['status'] in DONE,
                    **(dict(url=link(s['ref'])) if s['ref'] else {}),**(dict(error=s['error']) if s['error'] else {}),
                    **(answers(s) if s['result'] else {}))
    if run['kind']=='kaggle' and run['status'] not in DONE:
        execution.sync(run['id'])
        run=find(run['id'])
    out=dict(run=run['id'],on=run['kind'],status=run['status'],done=run['status'] in DONE)
    if run['kind']=='kaggle':
        out['url']=link(run['ref'])
        if run['status']=='failed':
            out['next']=f'The training worker failed. Try: gradienttensor recover {run["id"][:8]}'
        elif run['status']=='error':
            out['next']='The notebook stopped with an error. Open the link and read its log.'
    if run['kind']=='local':
        folder=store.ROOT/'runs'/run['id']
        seen=events(run['id'])
        try:
            out['steps']=json.loads((folder/'job.json').read_text())['steps']
        except (OSError,ValueError,KeyError):
            pass
        latest={}
        for e in seen:
            latest.update({k:e[k] for k in ('step','loss','reward','correctness','validation_step','validation_loss','validation_accuracy') if k in e})
        out['progress']=latest
        signal=rollouts(seen)
        if signal:
            out['rollouts']=signal
            if signal['updates']>=10 and signal['no_signal']>=.9*signal['updates']:
                out['warning']=('Almost every group scored the same, so the model is not learning. '+('Cancel, then ' if run['status'] not in DONE else '')
                                +'check the reward with: gradienttensor score. Easier prompts, a format weight or a higher temperature can help.')
        if run['status'] in ('failed','cancelled'):
            out['checkpoints']=checkpoints.checkpoints(folder)
        if run['status']=='failed':
            out.update(error=run['detail'],log=tail(run['id'],8))
    if run['report']:
        out['next']=f'gradienttensor report {run["report"][:8]}'
    return out


def kaggle_owner(given):
    if given:
        return given
    with store.connect() as db:
        row=db.execute('SELECT ref FROM cloud ORDER BY rowid DESC LIMIT 1').fetchone()
    if row:
        return row[0].split('/')[0]
    raise Problem('no_owner','Your Kaggle username is needed','Add --owner NAME. gradienttensor doctor --kaggle can show it')


def allowance():
    """Submissions left today. A guard against a looping agent, not a security boundary."""
    try:
        limit=int(os.getenv('GT_MAX_KAGGLE_RUNS',KAGGLE_LIMIT))
    except ValueError:
        raise Problem('bad_setting','GT_MAX_KAGGLE_RUNS must be a whole number') from None
    with store.connect() as db:
        used=db.execute("SELECT COUNT(*) FROM launches WHERE created>datetime('now','-1 day')").fetchone()[0]
    return dict(used=used,limit=limit)


def approve(args,what):
    """Uploads need a flag of their own, so an agent has to ask its user first."""
    if not args.accept_upload:
        raise Problem('needs_approval',f'This uploads {what} to a private Kaggle notebook and uses your Kaggle quota',
                      'Ask the user. If they agree, repeat the command with --accept-upload')
    left=allowance()
    if left['used']>=left['limit']:
        raise Problem('limit',f'{left["used"]} Kaggle submissions in the last 24 hours reached the limit of {left["limit"]}',
                      'Ask the user before raising GT_MAX_KAGGLE_RUNS')


def launched(key):
    with store.connect() as db:
        db.execute('INSERT INTO launches(id) VALUES (?)',(key,))


def detach(job,offline,device):
    """The worker must outlive this command."""
    subprocess.Popen([sys.executable,'-m','gradienttensor.commands','_supervise',job,device,'offline' if offline else 'online'],
                     stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)


def wait(run,seconds):
    end=time.monotonic()+seconds
    last=None
    while True:
        try:
            last=status(find(run['id']))
        except ValueError as exc:
            if run['kind'] not in ('kaggle','session'):
                raise
            # Kaggle requests fail now and then. The run itself goes on.
            last=dict(run=run['id'],status='unknown',done=False,error=str(exc))
        left=end-time.monotonic()
        if last['done'] or left<=0:
            if not last['done']:
                last['next']=f'Still going. Repeat: gradienttensor wait {run["id"][:8]}'
            return last
        time.sleep(min(left,20 if last.get('on')=='kaggle' or last.get('status')=='unknown' else 1))


# Reports ----------------------------------------------------------------------------------------

def finished(key):
    run=find(key)
    if run['kind']=='kaggle' and not run['report'] and run['status'] not in DONE:
        execution.sync(run['id'])
        run=find(run['id'])
    if not run['report']:
        raise Problem('not_finished',f'Run {run["id"][:8]} has no report. Its status is {run["status"]}',
                      f'gradienttensor {"status" if run["status"] in DONE else "wait"} {run["id"][:8]}')
    return run,history.read(run['report'])


def side(x):
    return dict(correct=x['correct'],n=x['n'],range=[round(x['low'],3),round(x['high'],3)])


def rollouts(seen):
    """What the reward did during GRPO, first and last quarter side by side."""
    groups=[e for e in seen if 'flat' in e]
    if not groups:
        return None
    part=max(1,len(groups)//4)
    def mean(rows,key):
        return round(sum(e[key] for e in rows)/len(rows),3)
    out=dict(updates=len(groups),no_signal=sum(e['flat'] for e in groups))
    for name,rows in (('first_quarter',groups[:part]),('last_quarter',groups[-part:])):
        out[name]=dict(reward=mean(rows,'reward'),
            well_formed=round(1-sum(e.get('invalid',0) for e in rows)/max(1,sum(e.get('rollouts',0) for e in rows)),3))
        if all('correctness' in e for e in rows):
            out[name]['correctness']=mean(rows,'correctness')
    return out


def summary(run,saved,examples=0):
    r=saved['report']
    s=evaluation.summarize(r)
    settings=r.get('settings') or {}
    out=dict(run=run['id'],report=r['job'],model=r['model'],objective=r['objective'],method=r['method'],steps=r['steps'],
        settings={k:settings[k] for k in ('lr','rank','alpha','dropout','targets','accumulation','precision','batching','seed') if k in settings},
        reward={k:v for k,v in (r.get('reward') or {}).items() if k!='labels'} or None,
        verdict=evaluation.verdict(s['test']),metric=evaluation.metric(r),
        test=dict(before=side(s['test']['before']),after=side(s['test']['after']),
                  **({} if s['test']['improved'] is None else dict(improved=len(s['test']['improved']),got_worse=len(s['test']['regressed'])))),
        reward_scores={k:dict(correctness=[round(v[t]['correctness'],3) for t in ('before','after')],
                              format=[round(v[t]['format'],3) for t in ('before','after')],n=v['n'])
                       for k,v in (r.get('reward_scores') or {}).items()} or None,
        cut_off=(lambda c:c and dict(before=c[0],after=c[1],tokens=r['data']['budget']))(evaluation.cut_off(r)),
        validation_loss=[round(r['before']['loss'],4),round(r['after']['loss'],4)],
        progress=[[p['step'],round(p['loss'],4),round(p['accuracy'],3)] for p in s['progress']],
        warnings=s['warnings'],adapter_reload_verified=r['reload_verified'],hardware=r['hardware'],seconds=round(r['seconds']),
        stage_seconds={k:round(v,1) for k,v in r['stage_seconds'].items()} if r.get('stage_seconds') else None,
        peak_gpu_mib=round(r['peak_bytes']/2**20) if r.get('peak_bytes') else None)
    signal=rollouts(saved['events'])
    if signal:
        out['rollouts']=signal
        per_update=max(e.get('rollouts',0) for e in saved['events'] if 'flat' in e)
        groups=per_update//(r['reward']['group']*(settings.get('accumulation') or 1))
        if groups>1:
            out['warnings']=out['warnings']+[f'An older version trained this run on {groups} GPUs, so every step used {groups} prompt groups instead of one. no_signal counts steps where all of them were flat.']
    if examples:
        out['answers']=[dict(before=a[:500],after=b[:500]) for a,b in
                        zip(r['test_before']['predictions'][:examples],r['test_after']['predictions'][:examples])]
        out['got_worse']=s['test']['examples'][:examples]
    return {k:v for k,v in out.items() if v is not None}


def ranking(keys,test):
    """Runs ordered by validation score. The test score stays out unless asked for: choosing by it would spoil it."""
    if len(set(keys))<2:
        raise Problem('too_few','Compare at least two runs')
    rows,splits=[],set()
    for key in keys:
        run,saved=finished(key)
        r=saved['report']
        splits.add(r.get('split_hash'))
        settings=r.get('settings') or {}
        row=dict(run=run['id'],model=r['model'],objective=r['objective'],method=r['method'],steps=r['steps'],lr=settings.get('lr'),rank=settings.get('rank'),**{k:settings[k] for k in ('precision','batching') if k in settings},
            reward={k:v for k,v in (r.get('reward') or {}).items() if k!='labels'} or None,
            validation=dict(before=round(r['before']['accuracy'],3),after=round(r['after']['accuracy'],3),n=len(r['after']['predictions']),
                            loss=round(r['after']['loss'],4)),seconds=round(r['seconds']))
        if test:
            s=evaluation.summarize(r)['test']
            row['test']=dict(before=side(s['before']),after=side(s['after']))
        rows.append(row)
    if len(splits)>1 or None in splits:
        raise Problem('different_data','These runs did not use the same examples and split, so their scores cannot be compared')
    rows.sort(key=lambda x:(-x['validation']['after'],x['validation']['loss']))
    n=rows[0]['validation']['n']
    lead=rows[0]['validation']['after']-rows[1]['validation']['after']
    return dict(ranked_by='validation',metric='final answer or exact match, then loss',runs=rows,
        note=(f'The lead of {round(lead*n)} of {n} validation examples is small. Treat these runs as equal or validate on more data.'
              if lead*n<max(3,n*.05) else 'Check the winner once on the test set with: gradienttensor report'))


def answers(session):
    r=session['result']
    names={c['id']:c['id'] for c in r['columns']}
    return dict(summary=r['summary'],items=[dict(prompt=i.get('text',i.get('prompt')),reference=i.get('reference'),
        answers={names[k]:v['text'] for k,v in i['outputs'].items()}) for i in r['items']])


# Commands ---------------------------------------------------------------------------------------

def doctor(args):
    able=execution.capabilities()
    missing=able['missing']
    out=dict(version=version(),python=sys.version.split()[0],workspace=str(store.ROOT),missing_packages=missing,
             devices=execution.probe(),kaggle=dict(cli=able['kaggle'],submissions_24h=allowance()))
    out['local_training']=not {'torch','transformers','peft'}.intersection(missing)
    out['local_grpo']=out['local_training'] and 'trl' not in missing
    out['local_qlora']=out['local_training'] and 'bitsandbytes' not in missing and out['devices']['cuda']
    if args.kaggle:
        listed=execution.cli('list','--mine','--page-size','1','--csv')
        match=re.search(r'^([A-Za-z0-9_-]+)/[A-Za-z0-9_-]+,',listed,re.M)
        out['kaggle'].update(signed_in=True,owner=match.group(1) if match else None)
    with store.connect() as db:
        store.recover_abandoned(db)
        active=db.execute("SELECT id FROM jobs WHERE status IN ('preparing','running','cancelling')").fetchone()
    out['active_local_run']=active[0] if active else None
    return out


def version():
    from importlib.metadata import PackageNotFoundError, version as installed
    try:
        return installed('gradienttensor')
    except PackageNotFoundError:
        return 'source'


STARTERS={
    'sft-labels':('Classify short reviews',lambda:(sentiment(),None)),
    'grpo-counting':('Continue number sequences with a numeric reward',lambda:(counting(),None)),
    'grpo-labels':('Classify with an exact label reward',lambda:(sentiment(),dict(template='label-v1',tokens=8))),
    'grpo-choice':('Multiple choice questions',lambda:(quiz(),dict(template='choice-v1',tokens=4))),
    'grpo-reasoning':('Word problems scored on the final number',lambda:(stories(),dict(template='answer-v1',tokens=192,group=4))),
}


def init(args):
    folder=Path(args.folder).expanduser()
    source,reward=STARTERS[args.template][1]()
    rows=source.rows if isinstance(source,Spec) else source
    if isinstance(source,Spec) and reward is None:
        job=source.model_dump(exclude={'rows'})
    else:
        job=dict(model=QWEN,objective='grpo',method='lora',steps=60,lr=1e-4,rank=8,seed=42,reward=Reward(**reward).model_dump())
    job={k:v for k,v in job.items() if v is not None}
    job['data']=dict(path='data.jsonl',prompt='prompt',completion='completion')
    targets=folder/'job.json',folder/'data.jsonl'
    if any(t.exists() for t in targets):
        raise Problem('exists',f'{folder} already has a job.json or data.jsonl','Choose another folder')
    folder.mkdir(parents=True,exist_ok=True)
    targets[0].write_text(json.dumps(job,indent=2)+'\n')
    targets[1].write_text(''.join(json.dumps(dict(prompt=r.prompt,completion=r.completion))+'\n' for r in rows))
    return dict(created=[str(t) for t in targets],rows=len(rows),
                note='The examples are made up. Replace data.jsonl with your own data.',next=f'gradienttensor check {targets[0]}')


def models(args):
    def about(key,name):
        return dict(id=key,name=name,chat=chat(key),
            sft=['lora']+(['qlora'] if decoder(key) else []),grpo=key in REINFORCE or outside(key))
    found=[about(k,card.NAMES[k]) for k in BUILTIN]+[about(k,v['name']) for k,v in local.known().items()]
    return dict(models=found,also='Add a public Llama-style, Qwen, Mistral, Gemma 3 or Nemotron model of up to about 8 billion parameters with: gradienttensor add-model OWNER/NAME. '
                'Import a folder with: gradienttensor import-model FOLDER. Public GPT-2 snapshots work as hf:owner/name@commit, supervised LoRA only')


def import_model(args):
    from .models import register
    try:
        key=register(args.path)
    except (OSError,KeyError,ImportError) as exc:
        raise Problem('import_failed',str(exc)) from exc
    return dict(id=key,name=local.info().get(key,{}).get('name','GPT-2 model'),chat=chat(key))


def add_model(args):
    from . import published
    try:
        found=published.request(args.name,args.revision)
    except ValueError as exc:
        raise Problem('not_added',str(exc)) from exc
    return dict(id=found['id'],name=found['name'],chat=found['chat'],license=found['license'],
        weights_gb=round(found['weight_bytes']/1e9,1),downloaded_mb=round(found['downloaded_bytes']/1e6,1),
        note='Only the small files were downloaded. The weights are downloaded where the model is trained. Use the id as "model" in a job.')


def check(args):
    spec,found=load(args.job,args.set)
    if args.fetch_tokenizer:
        path=checks.tokenizer_file(spec.model)
        if (checks.pinned(spec.model) or hosted(spec.model)) and not (path and path.is_file()):
            checks.fetch(spec.model)
    return examine(spec,found)


def preview(args):
    spec,_=load(args.job,args.set)
    if not spec.reward:
        raise Problem('no_reward','This job has no reward','Rewards need "objective": "grpo"')
    reference=spec.rows[args.row].completion if args.reference is None and args.row<len(spec.rows) else args.reference
    if reference is None:
        raise Problem('bad_row',f'The data has {len(spec.rows)} rows')
    parse(reference,spec.reward.template)
    return dict(template=spec.reward.template,reference=reference,
        scores=[dict(candidate=c,**{k:round(v,3) for k,v in score(spec.reward,reference,c).items()}) for c in args.candidate])


def train(args):
    from .cli import submit
    spec,found=load(args.job,args.set)
    seen=examine(spec,found)
    if not seen['ready']:
        raise Problem('not_ready','The job has problems',problems=seen['problems'])
    if args.on=='kaggle':
        gpu=args.accelerator=='gpu'
        if spec.method=='qlora' and not gpu:
            raise Problem('needs_gpu','QLoRA requires a Kaggle GPU')
        if gpu:
            refuse(spec)
        notebook=execution.notebook(spec)
        approve(args,f'{len(spec.rows)} examples and the project code')
        key=execution.push(execution.CloudJob(spec=spec,owner=kaggle_owner(args.owner),accelerator=args.accelerator,consent=True),notebook)
        launched(key)
    else:
        device=execution.local_check(spec,args.device=='cpu',args.device)
        key=submit(spec)
        detach(key,not args.download,device)
    return follow(key,args,dict(warnings=seen['warnings'],config_hash=seen['config_hash']))


def follow(key,args,extra):
    run=find(key)
    if args.wait:
        return dict(wait(run,args.wait),**extra)
    return dict(run=key,on=run['kind'],status=run['status'],**(dict(url=link(run['ref'])) if run.get('ref') else {}),
                **extra,next=f'gradienttensor wait {key[:8]}')


def runs(args):
    with store.connect() as db:
        store.recover_abandoned(db)
        found=[dict(run=r['id'],on='kaggle',status=r['status'],url=link(r['ref']),report=r['report']) for r in
               db.execute('SELECT * FROM cloud ORDER BY rowid DESC LIMIT ?',(args.limit,))]
        found+=[dict(run=r['id'],on='local',status=r['status'],report=r['id'] if r['status']=='completed' else None) for r in
                db.execute('SELECT * FROM jobs ORDER BY rowid DESC LIMIT ?',(args.limit,))]
    for f in found:
        saved=history.read(f['report']) if f['report'] else None
        if saved:
            r=saved['report']
            f.update(model=r['model'],objective=r['objective'],method=r['method'],steps=r['steps'],
                     test=[round(r['test_before']['accuracy'],3),round(r['test_after']['accuracy'],3)])
    return dict(workspace=str(store.ROOT),runs=[{k:v for k,v in f.items() if v is not None} for f in found])


def logs(args):
    run=find(args.run)
    if run['kind']!='local':
        raise Problem('not_local','Only local runs have a log here',link(run['ref']) if run.get('ref') else None)
    return dict(run=run['id'],status=run['status'],log=tail(run['id'],args.lines))


def cancel(args):
    run=find(args.run)
    if run['kind']!='local':
        raise Problem('not_local','Kaggle runs can only be stopped on Kaggle',link(run['ref']) if run.get('ref') else None)
    if run['status'] in DONE:
        raise Problem('finished',f'This run already stopped with status {run["status"]}')
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='cancelling' WHERE id=? AND status IN ('preparing','running')",(run['id'],))
    return dict(run=run['id'],status='cancelling',note='It stops after the current step and saves a checkpoint.')


def recover(args):
    run=find(args.run)
    if run['kind']!='kaggle':
        raise Problem('not_kaggle','Only failed Kaggle runs need recovery. Local runs keep their checkpoints')
    found=execution.recover(run['id'])
    return dict(run=run['id'],checkpoints=found['steps'],next=f'gradienttensor resume {run["id"][:8]} --total STEPS')


def resume(args):
    from .cli import continue_run
    run=find(args.run)
    if run['kind']=='kaggle':
        steps=execution.cloud_parent(run['id'])[1]['steps']
        step=args.step or max(steps,default=0)
        approve(args,'the original examples and the project code')
        key=execution.resume_cloud(run['id'],execution.CloudResume(step=step,total=args.total,consent=True))
        launched(key)
    elif run['kind']=='local':
        steps=checkpoints.checkpoints(store.ROOT/'runs'/run['id'])
        if not steps:
            raise Problem('no_checkpoint','This run saved no checkpoint','Start it again')
        step=args.step or steps[0]
        key,device=continue_run(run['id'],step,args.total)
        detach(key,True,device)
    else:
        raise Problem('not_here','Only runs started in this workspace can continue')
    return follow(key,args,dict(resumed_from=step))


def report(args):
    run,saved=finished(args.run)
    return summary(run,saved,args.examples)


def compare(args):
    return ranking(args.runs,args.test)


def ask(args):
    keys=[finished(k)[0]['report'] for k in args.runs]
    if args.held_out:
        items=play_service.prompts(keys[0])['items'][:args.held_out]
    elif args.file:
        try:
            items=[json.loads(l) for l in Path(args.file).expanduser().read_text(encoding='utf-8').splitlines() if l.strip()]
            items=[dict(text=i['prompt'],reference=i.get('reference',i.get('completion')),history=i.get('history',[])) for i in items]
        except (ValueError,KeyError,TypeError,AttributeError) as exc:
            raise Problem('bad_prompts','Each line needs a JSON object with a prompt and optionally a reference and history') from exc
    else:
        items=[dict(text=p) for p in args.prompt or []]
    if not items:
        raise Problem('no_prompts','Nothing to ask','Use --prompt, --file or --held-out')
    from .playground import Request
    remote=play_service.lookup(keys[0])['kind']=='kaggle'
    reward=(history.read(keys[0])['report'].get('reward') or {})
    tokens=args.tokens or (reward.get('tokens') if reward.get('template')=='answer-v1' else None) or 48
    request=Request(adapters=keys,items=items,tokens=tokens,consent=bool(args.accept_upload))
    if remote:
        approve(args,f'{len(items)} prompts')
    session=play_service.launch(request)
    if remote:
        launched(session['id'])
        return dict(run=session['id'],on='kaggle',status=session['status'],url=link(session['ref']),next=f'gradienttensor wait {session["id"][:8]}')
    # Local inference is a thread of this process, so this command stays until it ends.
    while session['status'] not in DONE:
        time.sleep(.5)
        session=play_service.session(session['id'])
    if session['error']:
        raise Problem('inference_failed',session['error'])
    return dict(run=session['id'],status=session['status'],**answers(session))


def export(args):
    run,_=finished(args.run)
    target=Path(args.output).expanduser()
    if target.exists():
        raise Problem('exists',f'{target} already exists','Choose another name')
    data=play_service.archive(run['report'])
    target.write_bytes(data)
    return dict(run=run['id'],file=str(target.resolve()),bytes=len(data),sha256=digest(data),
                note='LoRA adapter with a model card. It needs its base model.')


def merge(args):
    from .merge import NeedsDownload, export as write
    run,_=finished(args.run)
    try:
        found=write(run['report'],args.output,args.precision,args.download)
    except NeedsDownload as exc:
        raise Problem('needs_download',str(exc),'Repeat with --download to fetch it from Hugging Face (as large as the published weights). No data is sent') from exc
    return dict(run=run['id'],**found)


def guide(args):
    print((Path(__file__).parent/'guide.md').read_text(encoding='utf-8'))


def serve(args):
    import secrets
    import uvicorn
    from fastapi.staticfiles import StaticFiles
    from .cli import application
    page=execution.shipped('apps/web/dist','studio')
    if not (page/'index.html').is_file():
        sys.exit('The studio page is not built. Run: (cd apps/web && npm ci && npm run build)')
    token=secrets.token_hex(24)
    app=application(token)
    app.mount('/',StaticFiles(directory=page,html=True))
    print('http://127.0.0.1:8765/#'+token,flush=True)
    uvicorn.run(app,host='127.0.0.1',port=8765)


def demo(args):
    from .cli import submit
    from .core import fixture
    from .train import run
    job=submit(fixture())
    run(job)
    return dict(run=job,folder=str(store.ROOT/'runs'/job))


class Parser(argparse.ArgumentParser):
    def error(self,message):
        emit(dict(error=dict(code='usage',message=message,fix=self.format_usage().strip())))
        sys.exit(2)


def compact(value,depth=0):
    """JSON that keeps short parts on one line. Readable, and about half the length of indented output."""
    flat=json.dumps(value,ensure_ascii=False)
    if not isinstance(value,(dict,list)) or not value or (depth and len(flat)<=110):
        return flat
    pad=' '*(depth+1)
    parts=([json.dumps(str(k),ensure_ascii=False)+': '+compact(v,depth+1) for k,v in value.items()] if isinstance(value,dict)
           else [compact(v,depth+1) for v in value])
    opening,closing=('{','}') if isinstance(value,dict) else ('[',']')
    return opening+'\n'+',\n'.join(pad+p for p in parts)+'\n'+' '*depth+closing


def emit(value):
    print(compact(value),flush=True)


def count(low,high):
    def read(text):
        value=int(text)
        if not low<=value<=high:
            raise argparse.ArgumentTypeError(f'use {low} to {high}')
        return value
    return read


def parser():
    top=Parser(prog='gradienttensor',description='Post-train small language models here or on Kaggle. AI agents: run "gradienttensor guide" first.')
    commands=top.add_subparsers(required=True,dest='action',metavar='COMMAND')

    def add(name,action,about):
        p=commands.add_parser(name,help=about,description=about)
        p.set_defaults(run_command=action)
        return p

    def job(p):
        p.add_argument('job',help='job.json')
        p.add_argument('--set',action='append',default=[],metavar='NAME=VALUE',help='change one setting, such as lr=0.0005 or reward.group=4')

    def upload(p):
        p.add_argument('--accept-upload',action='store_true',help='the user agreed to a private Kaggle upload')

    def waiting(p):
        p.add_argument('--wait',type=count(1,43200),nargs='?',const=100,metavar='SECONDS',help='wait for the run, 100 seconds by default')

    add('guide',guide,'Show how to use this tool step by step')
    add('doctor',doctor,'Check packages, devices and limits').add_argument('--kaggle',action='store_true',help='also check the Kaggle sign-in online')
    p=add('init',init,'Create a starter job with made-up data')
    p.add_argument('template',choices=STARTERS,help='; '.join(f'{k}: {v[0]}' for k,v in STARTERS.items()))
    p.add_argument('folder')
    add('models',models,'List models and what each supports')
    add('import-model',import_model,'Import a model folder from this computer').add_argument('path')
    p=add('add-model',add_model,'Add a public Hugging Face model without downloading its weights')
    p.add_argument('name',metavar='OWNER/NAME')
    p.add_argument('--revision',help='commit, by default the current one')
    p=add('check',check,'Validate a job, its data, token lengths and memory without training')
    job(p)
    p.add_argument('--fetch-tokenizer',action='store_true',help='download the tokenizer (2-11 MB) to count tokens')
    p=add('score',preview,'Show how the reward scores given answers')
    job(p)
    p.add_argument('--candidate',action='append',required=True)
    p.add_argument('--reference',help='default: the answer of --row')
    p.add_argument('--row',type=count(0,4999),default=0)
    p=add('train',train,'Check a job and start it')
    job(p)
    p.add_argument('--on',choices=('local','kaggle'),required=True)
    p.add_argument('--device',choices=('auto','cpu','cuda','mps'),default='auto',help='local runs')
    p.add_argument('--download',action='store_true',help='local runs: allow downloading the base model')
    p.add_argument('--accelerator',choices=('gpu','cpu'),default='gpu',help='Kaggle runs')
    p.add_argument('--owner',help='Kaggle username, by default the last one used')
    upload(p)
    waiting(p)
    add('runs',runs,'List runs').add_argument('--limit',type=count(1,200),default=20)
    add('status',lambda a:status(find(a.run)),'Show the state of a run').add_argument('run')
    p=add('wait',lambda a:wait(find(a.run),a.timeout),'Wait until a run stops')
    p.add_argument('run')
    p.add_argument('--timeout',type=count(1,43200),default=100,metavar='SECONDS',help='100 by default; then it reports done: false')
    p=add('logs',logs,'Show the end of a local worker log')
    p.add_argument('run')
    p.add_argument('--lines',type=count(1,500),default=40)
    add('cancel',cancel,'Stop a local run after its current step').add_argument('run')
    add('recover',recover,'Find checkpoints of a failed Kaggle run').add_argument('run')
    p=add('resume',resume,'Continue a run from a checkpoint')
    p.add_argument('run')
    p.add_argument('--total',type=count(2,1000),required=True,help='step to stop at, counted from the start of the original run')
    p.add_argument('--step',type=count(1,999),help='checkpoint, by default the latest')
    upload(p)
    waiting(p)
    p=add('report',report,'Results of a finished run with a verdict')
    p.add_argument('run')
    p.add_argument('--examples',type=count(0,50),default=0,help='also show this many test answers')
    p=add('compare',compare,'Rank finished runs on validation data')
    p.add_argument('runs',nargs='+')
    p.add_argument('--test',action='store_true',help='also show test scores; do not use them to choose')
    p=add('ask',ask,'Give the same prompts to the base model and up to three adapters')
    p.add_argument('runs',nargs='+')
    source=p.add_mutually_exclusive_group()
    source.add_argument('--prompt',action='append')
    source.add_argument('--file',help='JSONL with prompt and optional reference and history')
    source.add_argument('--held-out',type=count(1,20),nargs='?',const=10,help='test prompts of the first run')
    p.add_argument('--tokens',type=count(1,256))
    upload(p)
    p=add('export',export,'Save an adapter as a ZIP with its model card')
    p.add_argument('run')
    p.add_argument('-o','--output',required=True)
    p=add('merge',merge,'Save base and adapter as one complete model folder')
    p.add_argument('run')
    p.add_argument('-o','--output',required=True,help='new folder')
    p.add_argument('--precision',choices=('base','float32'),default='base',help='base keeps the precision of the base weights; float32 is exact but larger')
    p.add_argument('--download',action='store_true',help='allow downloading the base model')
    add('serve',serve,'Open the studio in a browser')
    add('demo',demo,'Train the tiny test model in this process')
    return top


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if argv[:1]==['_supervise']:
        from .cli import supervise
        _,job,device,network=argv
        return supervise(job,device=='cpu',network=='offline',device)
    args=parser().parse_args(argv)
    try:
        result=args.run_command(args)
    except Problem as exc:
        fail(exc.payload)
    except ValidationError as exc:
        fail(dict(code='bad_job',message='The settings are not valid',problems=explain(exc)))
    except sqlite3.IntegrityError:
        fail(dict(code='busy',message='Another local run is active',fix='Wait for it or cancel it. See: gradienttensor runs'))
    except subprocess.TimeoutExpired:
        fail(dict(code='timeout',message='A helper process took too long. Try again'))
    except (ValueError,OSError,ImportError) as exc:
        fail(dict(code='failed',message=str(exc)[:1000]))
    if result is not None:
        emit(result)
        if result.get('ready') is False:
            sys.exit(1)


def fail(payload):
    emit(dict(error=payload))
    sys.exit(1)


if __name__=='__main__':
    main()
