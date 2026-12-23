"""Playground sessions and the adapter library. The API process never loads model weights."""
import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path

from pydantic import Field

from . import execution,history,store
from .core import Strict,digest
from .playground import Request,check_history,verify

busy=threading.Lock()
active=set()
JOB=re.compile('[a-f0-9]{32}')
FILE=re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
PENDING=('submitted','queued','running')
MAX_ZIP=64_000_000
MAX_FILES=256_000_000
TEMPLATE=Path('kaggle/GradientTensor.ipynb')


class Annotation(Strict):
    label: str = Field(default='',max_length=80)
    notes: str = Field(default='',max_length=1000)


def base_key(hashes):
    return digest(json.dumps(hashes,sort_keys=True).encode())


def checked_id(key):
    if not isinstance(key,str) or not JOB.fullmatch(key):
        raise ValueError('Invalid adapter')
    return key


def _accuracy(metrics):
    return metrics.get('accuracy') if isinstance(metrics,dict) else None


def _from_report(report,kind,ref,created):
    settings=report.get('settings') or {}
    return dict(id=report['job'],job=report['job'],kind=kind,ref=ref,created=created,
        model=report['model'],method=report.get('method','lora'),objective=report.get('objective','sft'),
        steps=report['steps'],rank=settings.get('rank'),lr=settings.get('lr'),seed=settings.get('seed'),
        reward=report.get('reward'),parent=report.get('parent_job'),hardware=report.get('hardware'),
        base=report['base'],adapter=report['adapter'],base_key=base_key(report['base']),
        test_before=_accuracy(report.get('test_before')),test_after=_accuracy(report.get('test_after')),
        test_size=len((report.get('test_after') or {}).get('predictions',[])))


def entries():
    """Every adapter with verified weights the studio can reach, keyed by its immutable ID."""
    with store.connect() as db:
        rows=db.execute("""SELECT h.id,h.payload,h.created,c.ref,j.id AS local FROM history h
            LEFT JOIN cloud c ON c.report=h.id AND c.status='complete'
            LEFT JOIN jobs j ON j.id=h.id AND j.status='completed'
            WHERE c.ref IS NOT NULL OR j.id IS NOT NULL ORDER BY h.rowid DESC""").fetchall()
        imported=db.execute('SELECT * FROM imported ORDER BY rowid DESC').fetchall()
        meta={r['id']:dict(r) for r in db.execute('SELECT * FROM adapter_meta')}
        exports={}
        for r in db.execute('SELECT adapter,COUNT(*) AS n,MAX(created) AS last FROM exports GROUP BY adapter'):
            exports[r['adapter']]=dict(count=r['n'],last=r['last'])
    found={}
    for row in rows:
        report=json.loads(row['payload'])['report']
        if not report.get('reload_verified') or not report.get('adapter') or not report.get('base'):
            continue
        kind='local' if row['local'] else 'kaggle'
        found[row['id']]=_from_report(report,kind,None if row['local'] else row['ref'],row['created'])
    local_bases={(e['base_key'],e['model'],e['method']):e['id'] for e in found.values() if e['kind']=='local'}
    for row in imported:
        manifest=json.loads(row['manifest'])
        entry=_from_report(dict(manifest,reload_verified=True,steps=manifest.get('steps') or 0),
                           'imported',None,row['created'])
        entry.update(id=row['id'],job=manifest['job'])
        entry['base_run']=local_bases.get((entry['base_key'],entry['model'],entry['method']))
        found[row['id']]=entry
    for key,entry in found.items():
        m=meta.get(key,{})
        entry.update(label=m.get('label',''),notes=m.get('notes',''),
                     exports=exports.get(key,dict(count=0,last=None)))
        entry['files']=len(entry['adapter'])
    return found


def catalog():
    return list(entries().values())


def lookup(key):
    entry=entries().get(checked_id(key))
    if not entry:
        raise ValueError('Adapter not found. A completed local run, a synced Kaggle run or an imported ZIP is required.')
    return entry


def annotate(key,note):
    lookup(key)
    with store.connect() as db:
        db.execute("""INSERT INTO adapter_meta(id,label,notes) VALUES (?,?,?) ON CONFLICT(id)
            DO UPDATE SET label=excluded.label,notes=excluded.notes,updated=CURRENT_TIMESTAMP""",
            (key,note.label.strip(),note.notes.strip()))
    return lookup(key)


# Adapter files ----------------------------------------------------------------------------------

def _fetch(entry,tmp,pattern):
    execution.cli('output',entry['ref'],'-p',tmp,'--file-pattern',pattern,'-o')
    return Path(tmp)/'lab'/'runs'/entry['job']


def _adapter_folder(entry,tmp):
    if entry['kind']=='local':
        return store.ROOT/'runs'/entry['job']/'adapter'
    if entry['kind']=='imported':
        return store.ROOT/'adapters'/entry['id']/'adapter'
    return _fetch(entry,tmp,rf'^lab/runs/{entry["job"]}/adapter/[^/]+$')/'adapter'


def manifest(entry):
    keys=('job','model','method','objective','steps','reward','settings','source','base','adapter',
          'quantization','packages','split_hash','config_hash','parent_job')
    if entry['kind']=='imported':
        with store.connect() as db:
            return json.loads(db.execute('SELECT manifest FROM imported WHERE id=?',(entry['id'],)).fetchone()[0])
    report=history.read(entry['job'])['report']
    return {k:report.get(k) for k in keys}


def archive(key):
    entry=lookup(key)
    with tempfile.TemporaryDirectory() as tmp:
        folder=_adapter_folder(entry,tmp)
        verify(folder,entry['adapter'])
        out=io.BytesIO()
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as zipped:
            for name in sorted(entry['adapter']):
                zipped.write(folder/name,'adapter/'+name)
            zipped.writestr('manifest.json',json.dumps(manifest(entry),indent=2))
        data=out.getvalue()
    with store.connect() as db:
        db.execute('INSERT INTO exports(adapter,sha256,bytes) VALUES (?,?,?)',
                   (key,hashlib.sha256(data).hexdigest(),len(data)))
    return data


def check(key):
    entry=lookup(key)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            verify(_adapter_folder(entry,tmp),entry['adapter'])
            if entry['kind']=='local':
                verify(store.ROOT/'runs'/entry['job']/'base',entry['base'])
    except ValueError as exc:
        return dict(ok=False,detail=str(exc),files=entry['files'])
    return dict(ok=True,detail='All recorded file hashes match',files=entry['files'],
                base_checked=entry['kind']=='local')


def import_archive(data):
    if len(data)>MAX_ZIP:
        raise ValueError('Adapter ZIP exceeds 64 MB')
    try:
        zipped=zipfile.ZipFile(io.BytesIO(data))
        infos=[i for i in zipped.infolist() if not i.is_dir()]
    except zipfile.BadZipFile as exc:
        raise ValueError('Not a ZIP archive') from exc
    if len(infos)>40:
        raise ValueError('Too many files in archive')
    files,raw,total={},None,0
    for info in infos:
        name=info.filename
        if name=='manifest.json':
            target=None
        elif name.startswith('adapter/') and FILE.fullmatch(name[8:]):
            target=name[8:]
        else:
            raise ValueError('Unexpected archive entry: '+name[:80])
        with zipped.open(info) as stream:
            body=stream.read(MAX_FILES-total+1)
        total+=len(body)
        if total>MAX_FILES:
            raise ValueError('Adapter files exceed 256 MB uncompressed')
        if target is None:
            raw=body
        else:
            files[target]=body
    if raw is None:
        raise ValueError('manifest.json missing. Export adapters from GradientTensor.')
    try:
        info=json.loads(raw)
        assert isinstance(info,dict)
        for k in ('job','model','method','objective'):
            assert isinstance(info.get(k),str)
        assert JOB.fullmatch(info['job']) and info['method'] in ('lora','qlora') and info['objective'] in ('sft','grpo')
        for k in ('base','adapter'):
            assert isinstance(info.get(k),dict) and info[k]
            assert all(FILE.fullmatch(n) and re.fullmatch('[a-f0-9]{64}',h) for n,h in info[k].items())
    except (ValueError,AssertionError,TypeError) as exc:
        raise ValueError('Invalid or incomplete manifest.json') from exc
    if set(files)!=set(info['adapter']):
        raise ValueError('Archive files do not match the manifest')
    for name,body in files.items():
        if hashlib.sha256(body).hexdigest()!=info['adapter'][name]:
            raise ValueError('Changed adapter file: '+name)
    key=digest(json.dumps(dict(base=info['base'],adapter=info['adapter']),sort_keys=True).encode())[:32]
    known=entries()
    for entry in known.values():
        if entry['adapter']==info['adapter'] and entry['base']==info['base']:
            return dict(id=entry['id'],created=False,detail=f'Already in the library as {entry["kind"]} adapter {entry["id"][:8]}')
    folder=store.ROOT/'adapters'
    folder.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage=Path(tmp)/'adapter'
        stage.mkdir()
        for name,body in files.items():
            (stage/name).write_bytes(body)
        (Path(tmp)/'manifest.json').write_bytes(raw)
        Path(tmp).rename(folder/key)
        Path(tmp).mkdir()
    with store.connect() as db:
        db.execute('INSERT INTO imported(id,manifest) VALUES (?,?)',(key,json.dumps(info,sort_keys=True)))
    return dict(id=key,created=True,detail='Imported and verified')


def remove(key):
    entry=lookup(key)
    if entry['kind']!='imported':
        raise ValueError('Only imported adapters can be removed here. Training runs keep their adapters as provenance.')
    with store.connect() as db:
        db.execute('DELETE FROM imported WHERE id=?',(key,))
        db.execute('DELETE FROM adapter_meta WHERE id=?',(key,))
    shutil.rmtree(store.ROOT/'adapters'/key,ignore_errors=True)


# Held-out prompts -------------------------------------------------------------------------------

def prompts(key):
    entry=lookup(key)
    if entry['kind']=='imported':
        raise ValueError('Held-out prompts are stored with training runs, not exported adapters')
    with tempfile.TemporaryDirectory() as tmp:
        if entry['kind']=='kaggle':
            folder=_fetch(entry,tmp,rf'^lab/runs/{entry["job"]}/splits\.json$')
        else:
            folder=store.ROOT/'runs'/entry['job']
        path=folder/'splits.json'
        if not path.is_file() or path.stat().st_size>40_000_000:
            raise ValueError('Split file unavailable')
        splits=json.loads(path.read_text())
    rows=splits.get('test') or []
    return dict(split='test',total=len(rows),
                items=[dict(text=r['prompt'],reference=r['completion'],history=r.get('history',[])) for r in rows[:20]])


# Sessions ---------------------------------------------------------------------------------------

def plan(request):
    known=entries()
    chosen=[]
    for key in request.adapters:
        if key not in known:
            raise ValueError('Adapter not found: '+key[:8])
        chosen.append(known[key])
    first=chosen[0]
    for e in chosen[1:]:
        if (e['base_key'],e['model'],e['method'],e['objective'])!=(first['base_key'],first['model'],first['method'],first['objective']):
            raise ValueError('Compared adapters must share the same base weights, update method and objective')
        if e['reward']!=first['reward']:
            raise ValueError('GRPO adapters must share the same reward configuration')
    kinds={e['kind'] for e in chosen}
    if 'kaggle' in kinds and kinds!={'kaggle'}:
        raise ValueError('Kaggle runs cannot share a session with local or imported adapters. '
                         'Their base weights are stored in different places.')
    return chosen,('kaggle' if 'kaggle' in kinds else 'local')


def _adapter_payload(e,folder):
    return dict(id=e['id'],job=e['job'],folder=str(folder),hashes=e['adapter'],label=e['label'] or e['id'][:8])


def _insert(key,status,location,ref,request):
    with store.connect() as db:
        db.execute('INSERT INTO sessions(id,status,location,ref,request) VALUES (?,?,?,?,?)',
                   (key,status,location,ref,request.model_dump_json()))


def _finish(key,status,result=None,error=None):
    with store.connect() as db:
        db.execute('UPDATE sessions SET status=?,result=?,error=? WHERE id=?',
                   (status,json.dumps(result) if result else None,error,key))


def notebook(base,adapters,request,key):
    template=json.loads(TEMPLATE.read_text())
    template['cells']=template['cells'][:3]
    template['cells'][0]['source']=['# GradientTensor · Playground session\n',
        'Compares the frozen base with attached run adapters. Contains the session prompts. Keep private.']
    payload=dict(base={k:v for k,v in base.items() if k!='folder'},
                 adapters=[{k:v for k,v in a.items() if k!='folder'} for a in adapters],
                 request=request.model_dump())
    encoded=base64.b64encode(json.dumps(payload).encode()).decode()
    code=f"""import base64
from gradienttensor.playground import Request, compare
data=json.loads(base64.b64decode('{encoded}'))
def locate(job):
    found=list(Path('/kaggle/input').rglob('lab/runs/'+job+'/report.json'))
    if len(found)!=1:
        raise ValueError('Expected one attached output for run '+job)
    return found[0].parent
base=dict(data['base'],folder=locate(data['base']['job']))
adapters=[dict(a,folder=locate(a['job'])/'adapter') for a in data['adapters']]
answer=compare(base,adapters,Request(**data['request']))
answer['id']='{key}'
Path('comparison.json').write_text(json.dumps(answer))
"""
    template['cells'].append(dict(cell_type='code',metadata={},outputs=[],execution_count=None,
                                  source=code.splitlines(True)))
    return template


def launch(request):
    chosen,location=plan(request)
    first=chosen[0]
    check_history(request.items,first['model'])
    base=dict(model=first['model'],method=first['method'],objective=first['objective'],
              hashes=first['base'],reward=first['reward'])
    key=uuid.uuid4().hex
    if location=='kaggle':
        if not request.consent:
            raise ValueError('Authorize the private Kaggle prompt upload first')
        base['job']=first['job']
        adapters=[_adapter_payload(e,'') for e in chosen]
        owner=first['ref'].split('/')[0]
        ref=execution.upload(owner,key[:16],first['method']=='qlora',notebook(base,adapters,request,key),
                             [e['ref'] for e in chosen])
        _insert(key,'submitted','kaggle',ref,request)
        return _stored(key)
    run=next((e['job'] for e in chosen if e['kind']=='local'),None) or first.get('base_run')
    if not run:
        raise ValueError('No local run with this base model. Train a run on this computer from the same base, '
                         'or compare the original run on Kaggle.')
    base['folder']=str(store.ROOT/'runs'/run)
    adapters=[_adapter_payload(e,(store.ROOT/'runs'/e['job'] if e['kind']=='local'
                                  else store.ROOT/'adapters'/e['id'])/'adapter') for e in chosen]
    if not busy.acquire(blocking=False):
        raise ValueError('A local playground session is already running')
    try:
        with store.connect() as db:
            if db.execute("SELECT 1 FROM jobs WHERE status IN ('running','preparing','cancelling')").fetchone():
                raise ValueError('Wait until local training finishes')
        _insert(key,'running','local',None,request)
        active.add(key)
    except BaseException:
        busy.release()
        raise
    threading.Thread(target=_work,args=(key,base,adapters,request),daemon=True).start()
    return _stored(key)


def _work(key,base,adapters,request):
    try:
        proc=subprocess.run([sys.executable,'-m','gradienttensor.playground'],
            input=json.dumps(dict(base=base,adapters=adapters,request=request.model_dump())),
            capture_output=True,text=True,timeout=1800,env=execution.environment(False,True))
        result=json.loads(proc.stdout) if proc.returncode==0 and proc.stdout.strip() else None
        if result is None:
            _finish(key,'error',error='Local inference failed. Check training dependencies and memory.')
        elif 'error' in result:
            _finish(key,'error',error=result['error'])
        else:
            _finish(key,'complete',result)
    except subprocess.TimeoutExpired:
        _finish(key,'error',error='Local inference exceeded 30 minutes. Use fewer prompts or tokens, or Kaggle.')
    except Exception as exc:
        _finish(key,'error',error=str(exc)[:500])
    finally:
        active.discard(key)
        busy.release()


def _sync(row):
    with store.connect() as db:
        if not db.execute('UPDATE sessions SET checked=? WHERE id=? AND checked<?',
                          (time.time(),row['id'],time.time()-15)).rowcount:
            return
    state=execution.remote_status(row['ref'])
    if state in ('queued','running'):
        with store.connect() as db:
            db.execute('UPDATE sessions SET status=? WHERE id=?',(state,row['id']))
        return
    if state!='complete':
        _finish(row['id'],'error',error=f'Kaggle notebook {state}. Open it for logs.')
        return
    with tempfile.TemporaryDirectory() as tmp:
        execution.cli('output',row['ref'],'-p',tmp,'--file-pattern','^comparison.json$','-o')
        path=Path(tmp)/'comparison.json'
        if not path.is_file() or path.stat().st_size>5_000_000:
            raise ValueError('Comparison output unavailable')
        result=json.loads(path.read_text())
    request=json.loads(row['request'])
    columns=[c.get('id') for c in result.get('columns',[])]
    if result.get('id')!=row['id'] or columns!=['base',*request['adapters']] or len(result.get('items',[]))!=len(request['items']):
        raise ValueError('Unexpected comparison output')
    _finish(row['id'],'complete',result)


def _shape(row):
    out=dict(row)
    out['request']=json.loads(out['request'])
    out['result']=json.loads(out['result']) if out['result'] else None
    out.pop('checked',None)
    return out


def _stored(key):
    with store.connect() as db:
        return _shape(db.execute('SELECT * FROM sessions WHERE id=?',(key,)).fetchone())


def session(key):
    with store.connect() as db:
        row=db.execute('SELECT * FROM sessions WHERE id=?',(key,)).fetchone()
    if not row:
        raise ValueError('Unknown session')
    if row['status'] in PENDING:
        if row['location']=='local' and key not in active:
            _finish(key,'error',error='The studio stopped before this session finished. Run it again.')
        elif row['location']=='kaggle':
            _sync(row)
        with store.connect() as db:
            row=db.execute('SELECT * FROM sessions WHERE id=?',(key,)).fetchone()
    return _shape(row)


def sessions():
    with store.connect() as db:
        rows=db.execute('SELECT id,status,location,ref,request,error,created FROM sessions ORDER BY rowid DESC LIMIT 200').fetchall()
    out=[]
    for r in rows:
        request=json.loads(r['request'])
        out.append(dict(id=r['id'],status=r['status'],location=r['location'],ref=r['ref'],error=r['error'],
                        created=r['created'],adapters=request['adapters'],prompts=len(request['items']),
                        first=request['items'][0]['text'][:120]))
    return out


def forget(key):
    with store.connect() as db:
        row=db.execute('SELECT status,location FROM sessions WHERE id=?',(key,)).fetchone()
        if not row:
            raise ValueError('Unknown session')
        if row['location']=='local' and key in active:
            raise ValueError('Wait until this session finishes')
        db.execute('DELETE FROM sessions WHERE id=?',(key,))
