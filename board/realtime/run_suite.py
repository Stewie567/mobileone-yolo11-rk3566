"""Actual board runs; no SSH credentials. Run as sudo python3 run_suite.py PHASE."""
import csv,json,os,subprocess,time,signal,sys
from pathlib import Path
R=Path(__file__).resolve().parent
G=[Path('/sys/devices/system/cpu/cpufreq/policy0/scaling_governor'),Path('/sys/class/devfreq/fde40000.npu/governor'),Path('/sys/class/devfreq/dmc/governor')]
F=[Path('/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq'),Path('/sys/class/devfreq/fde40000.npu/cur_freq'),Path('/sys/class/devfreq/dmc/cur_freq')]
def read(p):
 try:return p.read_text().strip()
 except OSError:return 'unavailable'
def main():
 assert os.getuid()==0
 phase=sys.argv[1];out=R/phase;out.mkdir(exist_ok=False)
 m=json.loads((R/'expected_manifest.json').read_text());models={x['label']:x for x in m['models']}
 specs=json.loads((R/(phase+'_plan.json')).read_text())
 before={str(p):read(p) for p in G};(out/'governors_before.json').write_text(json.dumps(before,indent=2))
 thermal=sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'));records=[]
 def stop(sig,frame):raise KeyboardInterrupt('signal '+str(sig))
 signal.signal(signal.SIGTERM,stop)
 with (out/'telemetry.csv').open('x',newline='') as tf:
  w=csv.writer(tf);w.writerow(['epoch','run','state']+[str(p) for p in F+thermal]);tf.flush()
  def snap(name,state):w.writerow([time.time(),name,state]+[read(p) for p in F+thermal]);tf.flush()
  proc=None
  try:
   for p in G:p.write_text('performance')
   time.sleep(2);assert [int(read(p)) for p in F]==[1800000,900000000,1056000000]
   for s in specs:
    name=s['id'];dest=out/name
    if s['task']=='micro':
     dest.mkdir();cmd=[str(R/'input_micro'),models[s['model']]['path'],str(Path(m['image_directory'])/m['images'][0]['name']),str(dest/'input_only.csv')]
    else:cmd=[str(R/'experiment'),models[s['model']]['path'],m['image_directory'],str(dest),s['mode'],s['task'],'20',str(s['count_or_rate']),str(s.get('duration',0)),s.get('policy','none')]
    record=dict(s,command=cmd,start_epoch=time.time());records.append(record);print('START',name,flush=True);snap(name,'before')
    with (out/(name+'.log')).open('x') as lf:
     proc=subprocess.Popen(cmd,cwd=R,stdout=lf,stderr=subprocess.STDOUT)
     while proc.poll() is None:
      snap(name,'running');time.sleep(1)
      if time.time()-record['start_epoch']>300:raise RuntimeError('300s process timeout '+name)
     record['returncode']=proc.returncode;record['end_epoch']=time.time();snap(name,'after');proc=None
    (out/'commands.json').write_text(json.dumps(records,indent=2))
    if record['returncode']!=0:
     if phase=='pilot':print('PILOT_FAILED',name,flush=True);continue
     raise RuntimeError('measurement failed '+name)
    if s['task']=='stream':
     rows=list(csv.DictReader((dest/'frames.csv').open()));n=int(s['count_or_rate']*s['duration']);assert len(rows)==n
     assert [int(x['seq']) for x in rows]==list(range(n))
     completed=[x for x in rows if x['status']=='1'];dropped=[x for x in rows if x['status']=='2'];assert len(completed)+len(dropped)==n
     v=next(x for x in json.loads((R/'validation_plan.json').read_text()) if x['model']==s['model'] and x['mode']=='u8_nhwc')
     baseline={x['image']:x['det_hash'] for x in csv.DictReader((R/'validation'/v['id']/'frames.csv').open())}
     assert all(x['det_hash']==baseline[x['image']] for x in completed)
     assert all(float(x['end_ms'])>=float(x['start_ms'])>=float(x['arrival_ms']) for x in completed)
     if s['policy']=='fifo':assert len(dropped)==0
     if s['policy']=='latest':assert max(int(x['queue_on_arrival']) for x in rows)<=1
     (dest/'checks.json').write_text(json.dumps({'arrivals':n,'completed':len(completed),'dropped':len(dropped),'all_accounted':True,'processed_predictions_match_baseline':True},indent=2))
    print('DONE',name,flush=True)
   (out/'COMPLETE').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
  finally:
   if proc is not None and proc.poll() is None:proc.terminate();proc.wait(timeout=15)
   restored=[]
   for p in G:
    try:p.write_text(before[str(p)]);restored.append({'path':str(p),'restored':read(p)==before[str(p)]})
    except Exception as e:restored.append({'path':str(p),'error':str(e)})
   (out/'governors_restored.json').write_text(json.dumps(restored,indent=2));(out/'commands.json').write_text(json.dumps(records,indent=2));print('RESTORED',restored,flush=True)
if __name__=='__main__':main()
