#!/usr/bin/env python3
"""Run the immutable board matrix with one process per run, plus restoration receipts.

Launch as the ordinary board account. The only privileged operations are three
governor writes via sudo -n tee, including their restoration.
"""
from pathlib import Path
import csv, os, json, hashlib, time, datetime, fcntl, signal, subprocess, sys, re, argparse, math, contextlib, shutil
ROOT=Path.cwd()
CPU=Path('/sys/devices/system/cpu/cpufreq/policy0')
NPU=Path('/sys/class/devfreq/fde40000.npu')
DMC=Path('/sys/class/devfreq/dmc')
G=[CPU/'scaling_governor',NPU/'governor',DMC/'governor']
F=[CPU/'scaling_cur_freq',NPU/'cur_freq',DMC/'cur_freq']
TEMP=[Path('/sys/class/thermal')/('thermal_zone%d'%i)/'temp' for i in [0,1]]
KEY=['cpu','npu','dram']
TARGET=[1800000,900000000,1056000000]
WARM=20
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def need(condition,why):
    if not condition:raise RuntimeError(why)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(4<<20):h.update(b)
    return h.hexdigest()
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def jread(p):return json.loads(Path(p).read_text())
def save(p,x):
    p=Path(p);t=p.with_suffix(p.suffix+'.writing')
    t.write_text(json.dumps(x,indent=2)+'\n')
    t.replace(p)
def readpaths(paths):return [p.read_text().strip() for p in paths]
def clocks():return list(map(int,readpaths(F)))
def governors():return dict(zip(KEY,readpaths(G)))
def change(p,v):
    need(p in G and re.fullmatch(r'[a-zA-Z0-9_-]+',v),'governor allowlist')
    subprocess.run(['sudo','-n','tee',str(p)],input=v+'\n',text=True,stdout=subprocess.DEVNULL,timeout=8,check=True)
    need(p.read_text().strip()==v,'governor write '+str(p))
def restore(before,dest):
    errors={}
    for k,p in zip(KEY,G):
        try:
            if p.read_text().strip()!=before[k]:change(p,before[k])
        except Exception as e:errors[k]=str(e)
    now=governors()
    result=dict(at=utc(),before=before,after=now,restored=(now==before and not errors),errors=errors)
    save(dest/'restored.json',result)
    print('RESTORED',result,flush=True)
    need(result['restored'],'restoration failed')
@contextlib.contextmanager
def performance(dest):
    before=governors()
    save(dest/'original.json',dict(at=utc(),governors=before,frequencies=clocks(),temperatures=readpaths(TEMP)))
    try:
        for p in G:change(p,'performance')
        time.sleep(2)
        need(clocks()==TARGET and set(governors().values())=={'performance'},'frequency lock')
        yield
    finally:
        for s in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP]:signal.signal(s,signal.SIG_IGN)
        restore(before,dest)
def predictions(path):
    d=path/'predictions'
    return {p.stem:sha(p) for p in sorted(d.glob('*.txt'))}
def evidence_id(m,split,mode='u8_nhwc'):
    return ('predict' if mode=='u8_nhwc' else 'check')+'_'+m+'_'+split+'_'+mode+'_r1'
def validate(s,dest,order):
    phase=s['phase'];n=int(s['count']);m=s['model'];split=s['split'];mode=s['mode']
    summary=jread(dest/'summary.json')
    need(summary['task']==phase and summary['count']==n and summary['mode']==mode and summary['warmup']==int(s['warm']),'summary')
    need(summary['images']==len(order) and summary['classes']==(4 if m.startswith('belt') else 6),'images/classes')
    if phase in ('micro','call'):
        rr=rows(dest/'calls.csv')
        need(len(rr)==n and [int(x['call']) for x in rr]==list(range(n)),'call count')
        need(all(math.isfinite(float(x['wall_ms'])) and float(x['wall_ms'])>0 for x in rr),'call time')
        if phase=='micro':need(all(float(x['thread_cpu_ms'])>=0 for x in rr),'thread clock')
        return dict(calls=n,checked=True)
    rr=rows(dest/'frames.csv')
    need([int(x['seq']) for x in rr]==list(range(n)),'sequence numbers')
    need([x['image'] for x in rr]==[order[i%len(order)] for i in range(n)],'manifest order')
    done=[x for x in rr if x['status']=='1'];dropped=[x for x in rr if x['status']=='2']
    need(len(done)+len(dropped)==n and done,'accounting')
    need(all(float(x['end_ms'])>=float(x['start_ms'])>=float(x['arrival_ms']) and float(x['total_ms'])>0 for x in done),'time order')
    for x in done:
        total=sum(float(x[k+'_ms']) for k in ('preprocess','prepare','input_api','run','get','post','cleanup'))
        need(abs(total-float(x['total_ms']))<1e-6,'stage sum')
    report=dict(arrivals=n,completed=len(done),replaced=len(dropped),checked=True)
    if phase!='stream':
        need(n==len(order)==len(done),'full pass')
        table=predictions(dest)
        need(set(table)=={Path(x).stem for x in order},'prediction names')
        for x in done:
            lines=(dest/'predictions'/(Path(x['image']).stem+'.txt')).read_text().splitlines()
            need(len(lines)==int(x['detections'])<=128,'prediction count')
            for line in lines:
                v=list(map(float,line.split()));need(len(v)==6 and all(map(math.isfinite,v)),'fields')
                c,p,u,w,b,h=v
                need(c==int(c) and 0<=c<summary['classes'] and 0.001<=p<=1.000001 and b>0 and h>0 and min(u-b/2,w-h/2)>=-1e-6 and max(u+b/2,w+h/2)<=1.000001,'prediction bounds')
        save(dest/'text_hashes.json',table)
    if phase in ('predict','check'):
        need(all(re.fullmatch('[0-9a-f]{64}',x['raw_sha256']) for x in done),'raw hashes')
    if phase=='predict':return report
    baseline=Path('raw')/evidence_id(m,split,'u8_nhwc' if phase=='check' else mode)
    prior=rows(baseline/'frames.csv')
    ref={x['image']:x for x in prior}
    mismatches=sum(x['det_hash']!=ref[x['image']]['det_hash'] for x in done)
    report['detection_hash_mismatches']=mismatches
    if phase!='stream':
        base_text=jread(baseline/'text_hashes.json')
        report['text_mismatches']=sum(table[k]!=base_text[k] for k in table)
    if phase=='check':
        bad=sum(x['raw_sha256']!=ref[x['image']]['raw_sha256'] for x in done)
        total=sum(int(x['elements']) for x in done)
        changed=sum(int(x['changed']) for x in done)
        need(total==n*8400*(64+summary['classes']+1),'numeric comparison count')
        report.update(raw_mismatches=bad,elements=total,changed=changed,max_abs=max(float(x['max_abs']) for x in done),mae=sum(float(x['sum_abs']) for x in done)/total)
        report['equivalent']=not (bad or mismatches or report['text_mismatches'] or changed)
    else:
        need(mismatches==0 and report.get('text_mismatches',0)==0,'timed detections differ from verified mode')
    if phase=='stream':
        if s['policy']=='fifo':need(len(dropped)==0,'FIFO drop')
        else:need(max(int(x['queue_on_arrival']) for x in rr)<=1,'latest queue size')
        for i,x in enumerate(rr):
            need(abs(float(x['scheduled_ms'])-1000*i/int(s['hz']))<1e-6,'release schedule')
            if x['status']=='2':
                need(i+1<n and x['drop_ms']==rr[i+1]['arrival_ms'] and float(x['drop_ms'])>=float(x['arrival_ms']),'replacement time')
    return report
def main():
    p=argparse.ArgumentParser()
    p.add_argument('batch')
    p.add_argument('--phases',nargs='+',default=[])
    p.add_argument('--models',nargs='+',default=[])
    p.add_argument('--check-governors',action='store_true')
    p.add_argument('--restore-only',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    need(re.fullmatch(r'[a-zA-Z0-9_-]+',args.batch),'batch name')
    need('rockchip,rk3566' in Path('/proc/device-tree/compatible').read_text(),'wrong target')
    lock=Path('board.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    batch=Path('logs')/args.batch
    if args.restore_only:
        before=jread(batch/'original.json')['governors'];restore(before,batch);return
    batch.mkdir(exist_ok=False,parents=True)
    print('START',utc(),os.getpid(),flush=True)
    def term(sig,frame):raise InterruptedError('interrupt '+str(sig))
    for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(s,term)
    if args.check_governors:
        with performance(batch):
            save(batch/'locked.json',dict(at=utc(),frequencies=clocks(),governors=governors(),temperatures=readpaths(TEMP)))
            print('LOCK VERIFIED',clocks(),flush=True)
            raise RuntimeError('deliberate restoration test')
    specs=rows('matrix.csv')
    ids=[s['id'] for s in specs]
    need(len(set(ids))==len(ids) and all(re.fullmatch('[0-9a-zA-Z_-]+',k) for k in ids),'matrix IDs')
    selected=[s for s in specs if s['phase'] in args.phases and (not args.models or s['model'] in args.models)]
    need(selected,'empty selection')
    config=jread('expected.json')
    need(sha('matrix.csv')==config['matrix_sha256'] and sha('build/sr_bench')==config['binary_sha256'],'program/matrix changed')
    for name in {s['model'] for s in selected}:
        need(re.fullmatch('[0-9a-zA-Z_-]+',name) and sha('models/'+name+'.rknn')==config['models'][name],'model '+name)
    need(sha('image_pack.sha256')==config['pack_sha256'],'image manifest changed')
    subprocess.run(['sha256sum','--quiet','--check','image_pack.sha256'],check=True)
    keys={s['model'].split('_')[0]+'_'+s['split'] for s in selected}
    need(keys<=set(config['orders']),'unregistered order')
    for key in keys:need(sha('data/'+key+'/order.txt')==config['orders'][key],'order mismatch')
    save(batch/'launch.json',dict(at=utc(),pid=os.getpid(),argv=sys.argv,expected=config,runner=sha(__file__),selected=[s['id'] for s in selected]))
    Path('references').mkdir(exist_ok=True);Path('raw').mkdir(exist_ok=True)
    proc=None;complete=[]
    with performance(batch), (batch/'telemetry.csv').open('x',newline='') as tf:
        w=csv.writer(tf,lineterminator='\n')
        w.writerow(['time_unix','id','state','cpu_khz','npu_hz','dram_hz','soc_mC','gpu_mC'])
        def snapshot(name,where):
            vals=clocks();heat=list(map(int,readpaths(TEMP)))
            w.writerow([time.time(),name,where,*vals,*heat]);tf.flush()
            need(vals==TARGET,'clock deviation '+str(vals));need(max(heat)<85000,'thermal stop')
        try:
            for s in selected:
                ident=s['id'];phase=s['phase'];m=s['model'];ds=m.split('_')[0]
                need(s['split'] in ('test','val') and ds in ('belt','neu'),'unknown dataset/split')
                out=Path('raw')/ident
                orderpath=Path('data')/(ds+'_'+s['split'])/'order.txt'
                order=orderpath.read_text().splitlines()
                if out.exists():
                    need(args.resume and (out/'successful.json').is_file(),'inspect existing '+ident)
                    old=jread(out/'successful.json')
                    need(old['model_sha256']==config['models'][m] and old['binary_sha256']==config['binary_sha256'] and old['matrix_sha256']==config['matrix_sha256'],'resume mismatch')
                    need(all(sha(out/k)==h for k,h in old['files'].items()),'resume file mismatch')
                    validate(s,out,order)
                    print('VERIFIED EXISTING',ident,flush=True);continue
                if phase=='stream' and s['mode']=='f16_bind_lut':
                    passed=jread(Path('raw')/evidence_id(m,s['split'],s['mode'])/'checks.json')
                    need(passed['equivalent'],'optimized replay gate')
                ref='-'
                if phase in ('predict','check') and re.search('_H[1-6]$',m):ref='references/'+m
                cmd=['build/sr_bench','models/'+m+'.rknn',str(orderpath),str(4 if ds=='belt' else 6),str(out),
                     s['mode'],phase,s['warm'],s['count'],s['hz'],s['duration'],s['policy'],ref]
                print('RUN',utc(),ident,flush=True)
                rec=dict(id=ident,batch=args.batch,start=utc(),cmd=cmd,binary_sha256=config['binary_sha256'],matrix_sha256=config['matrix_sha256'],model_sha256=config['models'][m],order_sha256=config['orders'][ds+'_'+s['split']])
                save(batch/'current.json',rec);snapshot(ident,'before')
                start=time.monotonic()
                with (batch/(ident+'.log')).open('xb') as f:
                    proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
                    rec['pid']=proc.pid;save(batch/'current.json',rec)
                    while proc.poll() is None:
                        snapshot(ident,'running')
                        need(time.monotonic()-start<600,'timeout '+ident)
                        try:proc.wait(timeout=1)
                        except subprocess.TimeoutExpired:pass
                    rec.update(exit=proc.returncode,end=utc(),elapsed=time.monotonic()-start)
                    proc=None
                snapshot(ident,'after')
                with (batch/'commands.jsonl').open('a') as fp:fp.write(json.dumps(rec)+'\n')
                need(rec['exit']==0,'process failed '+ident)
                checks=validate(s,out,order)
                save(out/'checks.json',checks)
                rec.update(files={str(k.relative_to(out)):sha(k) for k in sorted(out.glob('*')) if k.is_file()},log_sha256=sha(batch/(ident+'.log')))
                save(out/'successful.json',rec)
                complete.append(ident)
                print('DONE',ident,checks,flush=True)
                if phase=='check' and s['mode']!='u8_nchw' and not checks['equivalent']:
                    print('MISMATCH preserved for separate scoring',ident,flush=True)
            save(batch/'executed.json',dict(ids=complete,time=utc()))
        except BaseException as ex:
            save(batch/'failure.json',dict(at=utc(),error=repr(ex),completed=complete))
            raise
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill();proc.wait()
    save(batch/'complete.json',dict(at=utc(),executed=complete))
    print('BATCH COMPLETE',args.batch,len(complete),flush=True)
if __name__=='__main__':main()
