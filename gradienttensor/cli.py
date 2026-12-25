import argparse
import csv
from .devices import Device
from . import local, card, checks, evaluation, play_service, checkpoints, datasets, hub, history, execution
from .memory import estimate
from .rewards import Preview, score
from .core import counting
import json
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from pydantic import Field
from .playground import Request
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request as StarletteRequest
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .core import BUILTIN, IMPORTED, Spec, Strict, fixture, sentiment, unique_rows, chat, quiz, stories, REASONING
from .store import ROOT, connect, finish, recover_abandoned


class ModelFolder(Strict):
    path: str = Field(min_length=1,max_length=1000)


def submit(spec):
    job = uuid.uuid4().hex
    with connect() as db:
        recover_abandoned(db)
        db.execute("INSERT INTO jobs VALUES (?,'preparing','')",(job,))
        folder = ROOT/'runs'/job
        folder.mkdir(parents=True)
        (folder/'job.json').write_text(spec.model_dump_json())
    return job


def supervise(job,cpu=False,offline=False,device="auto"):
    try:
        with (ROOT/'runs'/job/'worker.log').open('w') as log:
            subprocess.run([sys.executable,'-m','gradienttensor.train',job],
                           env=execution.environment(cpu,offline,device),stdout=log,stderr=subprocess.STDOUT,check=True)
    except Exception as error:
        finish(connect(),job,'failed',str(error))


def application(token):
    def auth(authorization: str = Header(default='')):
        if not secrets.compare_digest(authorization,'Bearer '+token):
            raise HTTPException(401)
    app = FastAPI(dependencies=[Depends(auth)])
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])

    def checked(action,*args):
        try:
            return action(*args)
        except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
            raise HTTPException(422,str(exc)) from exc

    @app.get('/api/playground')
    def adapters():
        return play_service.catalog()

    @app.get('/api/playground/{key}/prompts')
    def held_out(key: str):
        return checked(play_service.prompts,key)

    @app.get('/api/sessions')
    def sessions():
        return play_service.sessions()

    @app.post('/api/sessions')
    def start_session(request: Request):
        return checked(play_service.launch,request)

    @app.get('/api/sessions/{key}')
    def get_session(key: str):
        return checked(play_service.session,key)

    @app.delete('/api/sessions/{key}')
    def delete_session(key: str):
        checked(play_service.forget,key)

    @app.post('/api/adapters/import')
    async def import_adapter(request: StarletteRequest):
        body=b''
        async for chunk in request.stream():
            body+=chunk
            if len(body)>play_service.MAX_ZIP:
                raise HTTPException(413,'Adapter ZIP exceeds 64 MB')
        return checked(play_service.import_archive,body)

    @app.get('/api/adapters/{key}')
    def export_adapter(key: str):
        return Response(checked(play_service.archive,key),media_type='application/zip',
            headers={'Content-Disposition':f'attachment; filename="adapter-{key[:8]}.zip"'})

    @app.put('/api/adapters/{key}')
    def annotate_adapter(key: str,note: play_service.Annotation):
        return checked(play_service.annotate,key,note)

    @app.post('/api/adapters/{key}/verify')
    def verify_adapter(key: str):
        return checked(play_service.check,key)

    @app.delete('/api/adapters/{key}')
    def delete_adapter(key: str):
        checked(play_service.remove,key)

    @app.get('/api/setup')
    def setup():
        return dict(counting=counting(),quiz=quiz(),stories=stories(),reasoning=REASONING,spec=sentiment(),demo=fixture(),models=list(BUILTIN)+sorted(p.name for p in (ROOT/'models').glob('*') if re.fullmatch('[a-f0-9]{64}|'+IMPORTED,p.name)),
                    names={k:v['name'] for k,v in local.info().items()})

    @app.post('/api/models')
    def import_model(source: ModelFolder):
        """Runs in its own process, because the server never loads a training backend."""
        path=Path(source.path).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise HTTPException(422,'Enter the full path of a folder on this computer')
        try:
            proc=subprocess.run([sys.executable,'-m','gradienttensor.cli','import-model',str(path)],
                                capture_output=True,text=True,timeout=1800,env=execution.environment(True,True))
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(422,'The import took too long') from exc
        lines=proc.stdout.strip().splitlines()
        if proc.returncode or not lines:
            message=next((l[7:] for l in reversed(proc.stderr.splitlines()) if l.startswith('Error: ')),
                         'The model could not be imported. Check that PyTorch and transformers are installed.')
            raise HTTPException(422,message)
        return dict(id=lines[-1])

    @app.post('/api/history')
    def remember(result: history.Result):
        try:
            return history.save(result)
        except ValueError as exc:
            raise HTTPException(409,str(exc)) from exc

    @app.get('/api/history')
    def reports():
        return history.summaries()

    @app.get('/api/history/{key}')
    def retrieve(key: str):
        result=history.read(key)
        if result is None:
            raise HTTPException(404,'Report not found')
        return dict(result,summary=evaluation.summarize(result['report']))

    @app.get('/api/history/{key}/card')
    def model_card(key: str):
        result=history.read(key)
        if result is None:
            raise HTTPException(404,'Report not found')
        try:
            return dict(name=f'model-card-{key[:8]}.md',text=card.render(result['report']))
        except (KeyError,TypeError,ValueError,AttributeError) as exc:
            raise HTTPException(422,'This report lacks the fields needed for a model card') from exc

    @app.get('/api/hub/{operation}')
    def discover(operation: str, q: str):
        try:
            if operation=='search':
                return hub.search(q)
            if operation=='resolve':
                return hub.resolve(q)
            raise HTTPException(404)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        except OSError as exc:
            raise HTTPException(502,'Hub request failed. Check the public model ID and connectivity.') from exc

    @app.post('/api/rewards/preview')
    def reward_preview(item: Preview):
        try:
            return score(item.reward,item.reference,item.candidate)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc

    @app.post('/api/datasets')
    def parse(upload: datasets.Upload):
        try:
            return datasets.inspect(upload)
        except (ValueError, csv.Error) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post('/api/datasets/parquet')
    async def parquet(request: StarletteRequest):
        body=bytearray()
        async for chunk in request.stream():
            body+=chunk
            if len(body)>datasets.MAX_PARQUET:
                raise HTTPException(413,'Choose a Parquet file under 100 MB')
        return await run_in_threadpool(checked,datasets.parquet,bytes(body))

    @app.post('/api/datasets/distinct')
    def distinct(upload: checks.Rows):
        rows,_=checked(checks.distinct,checked(unique_rows,upload.rows))
        if len(rows)<10:
            raise HTTPException(422,f'Only {len(rows)} prompts would remain. Training needs at least ten.')
        return dict(rows=rows,removed=len(upload.rows)-len(rows))

    @app.post('/api/checks')
    def check(request: checks.Check):
        return checked(checks.run,request)

    @app.post('/api/tokenizer')
    def tokenizer(request: checks.Tokenizer):
        try:
            checks.fetch(request.model)
        except ImportError as exc:
            raise HTTPException(422,'Install the tokenizers package on the studio host first.') from exc
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        except OSError as exc:
            raise HTTPException(502,'Tokenizer download failed. Check connectivity.') from exc

    @app.post('/api/memory')
    def memory(spec: Spec):
        return estimate(spec)

    @app.post('/api/manifest')
    def preview(data: checks.Rows):
        return datasets.manifest(checked(unique_rows,data.rows))

    @app.post('/api/notebook')
    def notebook(spec: Spec):
        try:
            return execution.notebook(spec)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc

    @app.get('/api/execution')
    def capabilities():
        return execution.capabilities()

    @app.get('/api/devices')
    def devices():
        try:
            return execution.probe()
        except (ValueError,subprocess.TimeoutExpired) as exc:
            raise HTTPException(503,'Device detection failed. Check local PyTorch or choose CPU.') from exc

    @app.post('/api/cloud')
    def launch(request: execution.CloudJob):
        try:
            return execution.push(request,notebook(request.spec))
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc

    @app.get('/api/cloud')
    def cloud():
        with connect() as db:
            rows=db.execute('''SELECT c.id,c.ref,c.status,c.report,
                COALESCE(json_extract(h.payload,'$.report.checkpoint_steps'),r.steps) AS steps,
                r.id IS NOT NULL AS recovered,r.planned
                FROM cloud c LEFT JOIN history h ON c.report=h.id LEFT JOIN recovered r ON r.id=c.id
                ORDER BY c.rowid DESC''')
            return [dict(**dict(r),checkpoints=json.loads(r['steps'] or '[]')) for r in rows]

    @app.post('/api/cloud/{key}/recover')
    def cloud_recover(key: str):
        try:
            return execution.recover(key)
        except (ValueError,OSError) as exc:
            raise HTTPException(422,str(exc)) from exc

    @app.post('/api/cloud/{key}/resume')
    def cloud_resume(key: str,request: execution.CloudResume):
        try:
            return execution.resume_cloud(key,request)
        except (ValueError,OSError) as exc:
            raise HTTPException(422,str(exc)) from exc

    @app.post('/api/cloud/{key}/refresh')
    def refresh(key: str):
        try:
            execution.sync(key)
        except ValueError as exc:
            raise HTTPException(502,str(exc)) from exc

    @app.post('/api/jobs')
    def create(spec: Spec,cpu: bool=False,offline: bool=True,device: Device="auto"):
        try:
            selected=execution.local_check(spec,cpu,device)
            job = submit(spec)
        except (ValueError,subprocess.TimeoutExpired) as exc:
            raise HTTPException(422,str(exc)) from exc
        except sqlite3.IntegrityError:
            raise HTTPException(409,'Another job is active')
        threading.Thread(target=supervise,args=(job,selected=="cpu",offline,selected),daemon=True).start()
        return job

    @app.get('/api/jobs')
    def jobs():
        with connect() as db:
            recover_abandoned(db)
            return [dict(r) for r in db.execute('SELECT * FROM jobs ORDER BY rowid DESC')]

    @app.get('/api/jobs/{job}')
    def inspect(job: str):
        with connect() as db:
            row = db.execute('SELECT * FROM jobs WHERE id=?',(job,)).fetchone()
            if row is None:
                raise HTTPException(404)
            events = [json.loads(r[0]) for r in db.execute(
                'SELECT payload FROM events WHERE job=? ORDER BY seq',(job,))]
            folder = ROOT/'runs'/job
            return dict(**dict(row),events=events,path=str(folder),
                checkpoints=checkpoints.checkpoints(folder) if row['status'] in ('failed','completed','cancelled') else [],
                report=json.loads((folder/'report.json').read_text()) if row['status']=='completed' else None)

    @app.post('/api/jobs/{job}/resume')
    def resume(job: str,request: execution.Resume):
        with connect() as db:
            row=db.execute('SELECT status FROM jobs WHERE id=?',(job,)).fetchone()
        if not row or row['status'] not in ('completed','failed','cancelled'):
            raise HTTPException(409,'Select a stopped local run')
        parent=ROOT/'runs'/job
        try:
            spec,device=checkpoints.prepare(parent,request.step,request.total)
            execution.local_check(spec,device=='cpu',device)
            child=submit(spec)
            try:
                checkpoints.link(ROOT/'runs'/child,parent,request.step)
            except OSError as exc:
                finish(connect(),child,'failed',str(exc))
                raise
        except sqlite3.IntegrityError:
            raise HTTPException(409,'Another local job is active')
        except (OSError,ValueError,KeyError,subprocess.TimeoutExpired) as exc:
            raise HTTPException(422,str(exc)) from exc
        threading.Thread(target=supervise,args=(child,device=='cpu',True,device),daemon=True).start()
        return child

    @app.post('/api/jobs/{job}/cancel')
    def cancel(job: str):
        with connect() as db:
            db.execute("UPDATE jobs SET status='cancelling' WHERE id=? AND status IN ('preparing','running')",(job,))

    return app


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True,dest='action')
    commands.add_parser('import-model').add_argument('path')
    commands.add_parser('serve')
    commands.add_parser('demo')
    args = parser.parse_args()
    if args.action=='import-model':
        from .models import register
        try:
            key=register(args.path)
        except (OSError,ValueError,KeyError,ImportError) as exc:
            sys.exit(f'Error: {exc}')
        name=local.info().get(key,{}).get('name','GPT-2 model')
        prompts='chat format, conversations supported' if chat(key) else 'plain text prompts'
        print(f'Imported {name} · {prompts}. Model ID:',file=sys.stderr)
        print(key)
    elif args.action=='demo':
        from .train import run
        job = submit(fixture())
        run(job)
        print(ROOT/'runs'/job)
    else:
        import uvicorn
        token = secrets.token_hex(24)
        app = application(token)
        app.mount('/',StaticFiles(directory='apps/web/dist',html=True))
        print('http://127.0.0.1:8765/#'+token,flush=True)
        uvicorn.run(app,host='127.0.0.1',port=8765)


if __name__=='__main__':
    main()
