import csv,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
assert (R/'validation/COMPLETE').exists()
def rows(p):return list(csv.DictReader(p.open()))
def texts(p):return {f.name:hashlib.sha256('\n'.join(f.read_text().splitlines()).encode()).hexdigest() for f in p.glob('*.txt')}
expected=json.loads((R/'prediction_text_sha256.json').read_text())
plan=json.loads((R/'validation_plan.json').read_text());checks=[]
for s in plan:
 p=R/'validation'/s['id'];a=rows(p/'frames.csv');assert len(a)==234
 reference=expected[s['model']];actual=texts(p/'predictions');assert set(reference)==set(actual) and len(actual)==234
 diff=[n for n in reference if reference[n]!=actual[n]]
 if 'Hybrid' in s['model']:
  h=s['model'].rsplit('-',1)[1];b=rows(R/'validation'/f'H{h}_u8_nhwc'/'frames.csv');rawdiff=sum(x['raw_hash']!=y['raw_hash'] for x,y in zip(a,b))
 else:rawdiff=0
 checks.append(dict(id=s['id'],prediction_mismatches=len(diff),raw_output_mismatches=rawdiff,examples=diff[:5],accepted=not diff and not rawdiff))
 if s['mode']!='u8_nchw':assert not diff and not rawdiff,checks[-1]
(R/'validation/correctness_gate.json').write_text(json.dumps(checks,indent=2))
assert not next(x for x in checks if x['id']=='H6_u8_nchw')['accepted'],'pilot counterexample changed; inspect'
# Establish the actual retained modes before formal measurements; do not use validation timing.
valid=[s for s in plan if s['mode']!='u8_nchw']
formal=[]
for r in range(1,4):
 order=list(range(len(valid))) if r==1 else list(reversed(range(len(valid)))) if r==2 else list(range(6,len(valid)))+list(range(6))
 for i in order:
  s=dict(valid[i]);s.update(id=f'r{r}_'+s['id'],task='formal',round=r);formal.append(s)
(R/'input_formal_plan.json').write_text(json.dumps(formal,indent=2))
paths=[('H6_default','MobileOne-Hybrid-6','u8_nhwc'),('H6_bound','MobileOne-Hybrid-6','f16_bind_lut'),('MobileOne_MMSE','MobileOne-MMSE','u8_nhwc'),('YOLO11n_MMSE','YOLO11n-MMSE','u8_nhwc')]
base=[]
for name,model,mode in paths:
 for rate in [10,20,30]:
  for policy in ['fifo','latest']:base.append(dict(id=f'{name}_{rate}_{policy}',model=model,mode=mode,task='stream',count_or_rate=rate,duration=12,policy=policy))
stream=[]
for r in range(1,4):
 order=base if r==1 else list(reversed(base)) if r==2 else base[12:]+base[:12]
 for s in order:stream.append(dict(s,id=f'r{r}_'+s['id'],round=r))
(R/'streams_plan.json').write_text(json.dumps(stream,indent=2))
long=[]
for r in range(1,4):
 for name,model,mode in (paths[1:3] if r!=2 else list(reversed(paths[1:3]))):long.append(dict(id=f'r{r}_{name}_30_latest_60s',model=model,mode=mode,task='stream',count_or_rate=30,duration=60,policy='latest',round=r))
(R/'long_streams_plan.json').write_text(json.dumps(long,indent=2))
micro=[]
for r in range(1,4):
 for model in (['MobileOne-Hybrid-6','MobileOne-MMSE'] if r!=2 else ['MobileOne-MMSE','MobileOne-Hybrid-6']):micro.append(dict(id=f'r{r}_{model}',model=model,task='micro',round=r))
(R/'micro_plan.json').write_text(json.dumps(micro,indent=2))
(R/'FORMAL_PROTOCOL_DECISION.md').write_text('Full 234-image correctness gate passed for six H6 paths and baseline/bound input for H1-H5. UINT8 NCHW is retained only as a failed correctness control and excluded from formal performance rankings. Native bound FP16 with LUT is selected for stream testing. Formal input runs: 54; 12-second arrival runs: 72; 60-second 30-image/s latest-image runs: 6 (H6 bound and MobileOne-MMSE); input-only micro runs: 6. No camera or field deadline claim.\n')
print('GATE PASSED; formal plans written',len(formal),len(stream),len(long),len(micro))
