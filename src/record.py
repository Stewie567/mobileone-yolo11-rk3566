"""Launch a logged command in its own process. Locks prevent duplicate work."""
from pathlib import Path
import os,sys,time,hashlib,datetime,subprocess,json,psutil
root=Path(__file__).resolve().parents[1]
(root/'logs').mkdir(exist_ok=True)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
def event(d):
    with open(root/'logs/runs.jsonl','a',encoding='utf8') as f: f.write(json.dumps(dict(at=utc(),**d),ensure_ascii=False)+'\n')
if __name__=='__main__':
    name=sys.argv[1]
    cmd=[sys.executable if a=='@py' else a for a in sys.argv[2:]]
    os.chdir(root)
    log=root/'logs'/f'{name}-{time.time_ns()}.log'
    lock=root/'logs'/f'{name}.active'
    if lock.exists():
        d=json.loads(lock.read_text())
        if psutil.pid_exists(d['pid']) and abs(psutil.Process(d['pid']).create_time()-d['created'])<1:raise SystemExit('Active process '+str(d))
        event(dict(name=name,stale=d))
        lock.rename(lock.with_suffix('.old'+str(time.time_ns())))
    with lock.open('x') as f: json.dump({'pid':os.getpid(),'created':psutil.Process().create_time()},f)
    rc=-1
    try:
        with log.open('xb') as f:
            p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1'))
            rec=dict(name=name,pid=p.pid,created=psutil.Process(p.pid).create_time(),cmd=cmd,log=log.relative_to(root).as_posix(),code={str(a):sha(a) for a in cmd[1:] if a.endswith(('.py','.sh','.yaml','.json')) and Path(a).is_file()})
            lock.write_text(json.dumps(rec))
            event(dict(**rec,state='start'))
            print(rec,flush=True)
            rc=p.wait()
    finally:
        if 'rec' in locals():event(dict(**rec,state='end',exit=rc,sha256=sha(log)))
        if 'p' not in locals() or p.poll() is not None:lock.unlink(missing_ok=True)
    print(log.read_text(encoding='utf8',errors='replace')[-1500:])
    raise SystemExit(rc)
