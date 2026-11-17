"""Analyze actual downloaded board records. Requires NumPy, no network/credentials."""
import argparse,csv,hashlib,json,statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]/'realtime'
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--records',type=Path,default=R/'records');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
B=a.records.resolve();A=a.output.resolve();A.mkdir(parents=True,exist_ok=False)
def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8')))
def writecsv(p,rows):
 with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def avg(a):return float(np.mean(a))
def quant(a,q):return float(np.quantile(a,q))
def txts(p):return {x.name:x.read_text().splitlines() for x in p.glob('*.txt')}
gate=json.loads((B/'validation/correctness_gate.json').read_text())
assert sum(x['accepted'] for x in gate)==18
identity=json.loads((B/'evidence/identity.json').read_text())
previous=json.loads((R/'prior_context.json').read_text())
assert identity['runtime']['sha256']==previous['runtime_sha256'],'runtime differs from prior experiment'
baseline={}
for spec in json.loads((B/'validation_plan.json').read_text()):
 if spec['mode']=='u8_nhwc':baseline[spec['model']]={r['image']:r for r in readcsv(B/'validation'/spec['id']/'frames.csv')}
for spec in json.loads((B/'validation_plan.json').read_text()):
 rows=readcsv(B/'validation'/spec['id']/'frames.csv');b=baseline[spec['model']]
 assert len(rows)==234 and {x['image'] for x in rows}==set(b)
 rawdiff=sum(x['raw_hash']!=b[x['image']]['raw_hash'] for x in rows)
 recorded=next(x for x in gate if x['id']==spec['id'])
 assert rawdiff==recorded['raw_output_mismatches']
 if recorded['accepted']:assert all(x['det_hash']==b[x['image']]['det_hash'] for x in rows)
allchecks=[];inputruns=[]
stages=['preprocess_ms','prepare_ms','input_api_ms','run_ms','get_ms','post_ms','cleanup_ms','total_ms','prepare_cpu_ms','input_cpu_ms']
for s in json.loads((B/'input_formal/commands.json').read_text()):
 assert s['returncode']==0;p=B/'input_formal'/s['id'];rows=readcsv(p/'frames.csv');assert len(rows)==234
 b=baseline[s['model']];assert all(x['det_hash']==b[x['image']]['det_hash'] for x in rows)
 vs=next(v for v in json.loads((B/'validation_plan.json').read_text()) if v['model']==s['model'] and v['mode']==s['mode'])
 # Full prediction text is not distributed. Check per-image detection fingerprints above.
 assert all(x['det_hash']==y['det_hash'] for x,y in zip(rows,readcsv(B/'validation'/vs['id']/'frames.csv')))
 times=np.array([float(x['total_ms']) for x in rows]);z={k:s[k] for k in ['id','model','mode','round']};z['n']=len(rows)
 for k in stages:z[k]=avg([float(x[k]) for x in rows])
 z.update(p50_ms=quant(times,.5),p95_ms=quant(times,.95),p99_ms=quant(times,.99),max_ms=float(max(times)),images_s=1000/avg(times))
 summary=json.loads((p/'summary.json').read_text());z['allocation_ms']=summary['allocation_ms'];z['binding_ms']=summary['binding_ms'];inputruns.append(z)
 allchecks.append({'phase':'input_formal','id':s['id'],'correct_outputs':len(rows)})
writecsv(A/'input_rounds.csv',inputruns)
groups=defaultdict(list)
for x in inputruns:groups[(x['model'],x['mode'])].append(x)
inputs=[]
for (model,mode),xs in groups.items():
 assert len(xs)==3;z={'model':model,'mode':mode,'rounds':3,'images_per_round':234}
 for k in stages+['p95_ms','p99_ms','max_ms','images_s','allocation_ms','binding_ms']:z[k+'_mean']=avg([x[k] for x in xs]);z[k+'_sd']=statistics.stdev(x[k] for x in xs)
 inputs.append(z)
writecsv(A/'input_summary.csv',inputs)
micro=[]
for s in json.loads((B/'micro/commands.json').read_text()):
 rows=readcsv(B/'micro'/s['id']/'input_only.csv');assert len(rows)==101;z={k:s[k] for k in ['id','model','round']};z.update(first_wall_ms=float(rows[0]['wall_ms']),first_cpu_ms=float(rows[0]['thread_cpu_ms']),repeat_wall_ms=avg([float(x['wall_ms']) for x in rows[1:]]),repeat_cpu_ms=avg([float(x['thread_cpu_ms']) for x in rows[1:]]));micro.append(z)
writecsv(A/'input_only_rounds.csv',micro)
streams=[]
for phase in ['streams','long_streams']:
 for s in json.loads((B/phase/'commands.json').read_text()):
  assert s['returncode']==0;rows=readcsv(B/phase/s['id']/'frames.csv');n=int(s['duration']*s['count_or_rate']);assert len(rows)==n
  completed=[x for x in rows if int(x['status'])==1];dropped=[x for x in rows if int(x['status'])==2];assert len(completed)+len(dropped)==n
  assert [int(x['seq']) for x in rows]==list(range(n));assert all(x['det_hash']==baseline[s['model']][x['image']]['det_hash'] for x in completed)
  assert all(float(x['end_ms'])>=float(x['start_ms'])>=float(x['arrival_ms']) for x in completed)
  assert all(float(x['drop_ms'])>=float(x['arrival_ms']) for x in dropped)
  if s['policy']=='fifo':assert not dropped
  if s['policy']=='latest':assert max(int(x['queue_on_arrival']) for x in rows)<=1
  z={k:s[k] for k in ['id','model','mode','round','policy','duration','count_or_rate']};z['phase']=phase;window=s['duration']*1000.
  summary=json.loads((B/phase/s['id']/'summary.json').read_text());wall=summary['wall_ms']
  z.update(arrivals=n,completed=len(completed),dropped=len(dropped),drop_percent=len(dropped)/n*100,completed_in_arrival_window=sum(float(x['end_ms'])<=window for x in completed),queue_max=max(int(x['queue_on_arrival']) for x in rows),backlog_at_window_end=sum(float(x['arrival_ms'])<=window<float(x['end_ms']) for x in completed),waiting_at_window_end=sum(float(x['arrival_ms'])<=window<float(x['start_ms']) for x in completed),drain_ms=max(0,wall-window),wall_ms=wall)
  z['window_throughput']=z['completed_in_arrival_window']/s['duration'];z['drained_throughput']=len(completed)/(max(wall,window)/1000)
  for budget in [50,100]:
   timely=sum(float(x['end_ms'])-float(x['arrival_ms'])<=budget for x in completed)
   z[f'timely_{budget}ms_count']=timely;z[f'timely_{budget}ms_arrival_percent']=timely/n*100
  measures={'service':[float(x['end_ms'])-float(x['start_ms']) for x in completed],'wait':[float(x['start_ms'])-float(x['arrival_ms']) for x in completed],'response':[float(x['end_ms'])-float(x['arrival_ms']) for x in completed],'scheduled_response':[float(x['end_ms'])-float(x['scheduled_ms']) for x in completed],'release_lateness':[float(x['arrival_ms'])-float(x['scheduled_ms']) for x in rows]}
  for k,values in measures.items():
   z[k+'_mean_ms']=avg(values)
   for lab,q in [('p50',.5),('p95',.95),('p99',.99),('max',1)]:z[k+'_'+lab+'_ms']=quant(values,q)
  for k in stages:z[k]=avg([float(x[k]) for x in completed])
  streams.append(z);allchecks.append({'phase':phase,'id':s['id'],'correct_outputs':len(completed),'accounted_arrivals':n,'drops':len(dropped)})
writecsv(A/'stream_rounds.csv',streams)
groups=defaultdict(list)
for x in streams:groups[(x['model'],x['mode'],x['policy'],x['duration'],x['count_or_rate'])].append(x)
ss=[]
metrics=['drop_percent','window_throughput','drained_throughput','queue_max','backlog_at_window_end','waiting_at_window_end','drain_ms','service_mean_ms','service_p95_ms','service_p99_ms','wait_mean_ms','wait_p95_ms','wait_p99_ms','response_mean_ms','response_p95_ms','response_p99_ms','response_max_ms','scheduled_response_p95_ms','release_lateness_p95_ms','release_lateness_max_ms']
metrics+=['timely_50ms_arrival_percent','timely_100ms_arrival_percent']
for (model,mode,policy,duration,rate),xs in groups.items():
 assert len(xs)==3;z=dict(model=model,mode=mode,policy=policy,duration_s=duration,arrival_rate=rate,rounds=3,arrivals_total=sum(x['arrivals'] for x in xs),completed_total=sum(x['completed'] for x in xs),dropped_total=sum(x['dropped'] for x in xs))
 for k in metrics:z[k+'_mean']=avg([x[k] for x in xs]);z[k+'_sd']=statistics.stdev(x[k] for x in xs)
 ss.append(z)
writecsv(A/'stream_summary.csv',ss)
telemetry=[]
for phase in ['pilot','validation','micro','input_formal','streams','long_streams']:
 assert (B/phase/'COMPLETE').exists();rest=json.loads((B/phase/'governors_restored.json').read_text());assert all(x['restored'] for x in rest)
 rows=readcsv(B/phase/'telemetry.csv');freqkeys=[k for k in rows[0] if 'freq' in k];temps=[int(r[k])/1000 for r in rows for k in r if '/thermal_zone' in k and r[k]!='unavailable'];z={'phase':phase,'samples':len(rows),'min_temp_C':min(temps),'max_temp_C':max(temps),'frequencies':{k:sorted({r[k] for r in rows}) for k in freqkeys},'governors_restored':True};telemetry.append(z)
(A/'telemetry_summary.json').write_text(json.dumps(telemetry,indent=2))
# No dependency on an unpublished manuscript or bulk predictions.
result={'validation_cases':19,'valid_cases':18,'rejected_case':'H6_u8_nchw','formal_input_runs':len(inputruns),'continuous_runs':len(streams),'micro_runs':len(micro),'correct_formal_input_predictions':sum(x['correct_outputs'] for x in allchecks if x['phase']=='input_formal'),'correct_stream_predictions':sum(x['correct_outputs'] for x in allchecks if x['phase']!='input_formal'),'stream_arrivals':sum(x.get('accounted_arrivals',0) for x in allchecks),'all_arrivals_accounted':True,'verification_scope':'released per-image detection fingerprints, timing, accounting and telemetry; exact prediction-text match is an archived author check','checks':allchecks}
(A/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
