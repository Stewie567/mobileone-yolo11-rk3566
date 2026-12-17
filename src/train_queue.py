import sys,os,subprocess,json,time,psutil
from record import root,utc,sha,event
from pathlib import Path
os.chdir(root)
smoke='--smoke' in sys.argv
trial=sys.argv[sys.argv.index('--trial')+1] if '--trial' in sys.argv else 'v1'
phase='smoke' if smoke else 'formal'
if not smoke and '--resume' not in sys.argv:
    print('Use a separate workspace for a reproduction. The source package and fixed splits are checked before training.')
lock=root/'logs/gpu.lock'
if lock.exists():
    info=json.loads(lock.read_text())
    if psutil.pid_exists(info['pid']) and abs(psutil.Process(info['pid']).create_time()-info['start'])<1:raise RuntimeError('GPU queue active')
    lock.rename(lock.with_suffix('.old'+str(time.time_ns())))
with lock.open('x') as f:json.dump(dict(pid=os.getpid(),start=psutil.Process().create_time(),phase=phase),f)
try:
    for tag in json.loads((root/'protocol/frozen.json').read_text())['training']:
        out=(root/'smoke'/trial/'training' if smoke else root/'training')/tag
        if (out/'complete.json').exists():
            f=json.loads((out/'complete.json').read_text())
            assert sha(out/'weights/last.pt')==f['last_sha256'] and f['epoch']==(1 if smoke else 100)
            print('Already verified',tag); continue
        cmd=[sys.executable,'src/record.py',f'{phase}-{trial}-{tag}','@py','src/train_fixed.py',tag]+[v for v in sys.argv[1:] if v!='--resume']
        if out.exists():
            if '--resume' not in sys.argv:raise RuntimeError('check unfinished '+str(out))
            cmd.append('--resume')
        print('LAUNCH',utc(),cmd,flush=True)
        subprocess.run(cmd,env=dict(os.environ,PYTHONHASHSEED='42',PYTHONUTF8='1'),check=True)
finally:
    lock.unlink(missing_ok=True)
print('QUEUE_FINISHED',utc(),flush=True)
