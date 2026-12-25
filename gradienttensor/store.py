import json
import os
import sqlite3
from pathlib import Path

ROOT = Path(os.getenv('GT_HOME', '.lab')).resolve()
_ready = set()


def connect():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / 'registry.sqlite'
    known = path in _ready and path.exists()
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    if known:
        return db
    # Schema setup runs once per database per process. Repeating it on every request made
    # plain reads contend for the write lock with an active training worker.
    db.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS comparisons(id TEXT PRIMARY KEY,job TEXT,ref TEXT);
    CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,status TEXT NOT NULL,location TEXT NOT NULL,
      ref TEXT,request TEXT NOT NULL,result TEXT,error TEXT,checked REAL DEFAULT 0,
      created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS adapter_meta(id TEXT PRIMARY KEY,label TEXT NOT NULL DEFAULT '',
      notes TEXT NOT NULL DEFAULT '',updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS exports(seq INTEGER PRIMARY KEY,adapter TEXT NOT NULL,sha256 TEXT NOT NULL,
      bytes INTEGER NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS imported(id TEXT PRIMARY KEY,manifest TEXT NOT NULL,
      created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS history(id TEXT PRIMARY KEY, payload TEXT NOT NULL,
      created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS cloud(id TEXT PRIMARY KEY,ref TEXT UNIQUE,status TEXT,
      hash TEXT,checked REAL DEFAULT 0,report TEXT);
    CREATE TABLE IF NOT EXISTS recovered(id TEXT PRIMARY KEY,job TEXT NOT NULL,steps TEXT NOT NULL,
      device TEXT NOT NULL,objective TEXT NOT NULL,checked TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,planned INTEGER);
    CREATE TABLE IF NOT EXISTS launches(id TEXT PRIMARY KEY,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, status TEXT, detail TEXT);
    CREATE UNIQUE INDEX IF NOT EXISTS exclusive_worker ON jobs((1))
      WHERE status IN ('preparing','running','cancelling');
    CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, job TEXT, payload TEXT);
    """)
    if 'planned' not in {r['name'] for r in db.execute('PRAGMA table_info(recovered)')}:
        try:
            db.execute('ALTER TABLE recovered ADD COLUMN planned INTEGER')
        except sqlite3.OperationalError as exc:
            if 'duplicate column' not in str(exc):  # another process upgraded it first
                raise
    _ready.add(path)
    return db


def event(db, job, **values):
    with db:
        db.execute('INSERT INTO events(job,payload) VALUES (?,?)', (job,json.dumps(values)))


def finish(db, job, status, detail=''):
    with db:
        db.execute("""UPDATE jobs SET status=CASE WHEN status='cancelling' THEN 'cancelled'
                    ELSE ? END, detail=? WHERE id=? AND status IN
                    ('running','preparing','cancelling')""", (status,detail,job))


def worker_lock(folder):
    """Hold the POSIX worker lease until the job reaches a terminal state."""
    if os.name!='posix':
        from contextlib import nullcontext
        return nullcontext()
    import fcntl
    lease=(folder/'worker.lock').open('a+b')
    try:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        lease.close()
        raise
    return lease


def recover_abandoned(db):
    if os.name!='posix':
        return
    rows=db.execute("SELECT id FROM jobs WHERE status IN ('running','cancelling')").fetchall()
    for row in rows:
        folder=ROOT/'runs'/row['id']
        if not (folder/'worker.lock').is_file():
            continue
        try:
            with worker_lock(folder):
                finish(db,row['id'],'failed','Worker exited unexpectedly. Check available checkpoints.')
        except BlockingIOError:
            continue
