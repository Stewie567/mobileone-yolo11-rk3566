"""Safely stage and verify a returned board batch with an external SHA-256 receipt."""
from record import root,sha,utc
from pathlib import Path
import csv,tarfile,json,hashlib,sys,shutil,os,collections
base=root/'board';batch=sys.argv[1];expected=sys.argv[2]
assert batch.isalnum()
pack=base/(batch+'.tar.gz')
assert sha(pack)==expected
staged=base/'received'/batch
if not staged.exists():
    with tarfile.open(pack) as tar:
        for m in tar.getmembers():
            assert m.isfile() or m.isdir()
            assert staged in (staged/m.name).resolve().parents
            assert Path(m.name).parts[0] in ('logs','raw')
        tar.extractall(staged)
def read(p):return json.loads(p.read_text())
def rows(p):return list(csv.DictReader(p.open()))
def check_clock(p):
    records=rows(p/'telemetry.csv')
    assert all([int(x[k]) for k in ('cpu_khz','npu_hz','dram_hz')]==[1800000,900000000,1056000000] for x in records)
    return records
logs=staged/'logs'/batch
doc=read(logs/'launch.json')
restored=read(logs/'restored.json');assert restored['restored'] and restored['before']==restored['after']==read(logs/'original.json')['governors']
plans={s['id']:s for s in rows(root/'protocol/matrix.csv')}
assert doc['expected']['binary_sha256']==(base/'binary.sha256').read_text().split()[0] and doc['expected']['matrix_sha256']==sha(root/'protocol/matrix.csv')
assert doc['runner']==sha(root/'board/src/run_matrix.py')
records=check_clock(logs);ids=read(logs/'complete.json')['executed']
assert len(set(ids))==len(ids) and {x.name for x in (staged/'raw').iterdir()}==set(ids)
assert ids==[json.loads(x)['id'] for x in (logs/'commands.jsonl').read_text().splitlines()]
def base_id(model,split,mode='u8_nhwc'):
    return ('predict' if mode=='u8_nhwc' else 'check')+'_'+model+'_'+split+'_'+mode+'_r1'
def record_path(k):
    return (staged if (staged/'raw'/k).exists() else base)/'raw'/k
def digestmap(p):
    return {k.stem:sha(k) for k in (p/'predictions').glob('*.txt')}
summary=[];verify={}
for key in ids:
    s=plans[key];folder=staged/'raw'/key
    success=read(folder/'successful.json');checks=read(folder/'checks.json');summ=read(folder/'summary.json')
    assert success['id']==key and success['batch']==batch and success['exit']==0
    assert success['log_sha256']==sha(logs/(key+'.log'))
    log=(logs/(key+'.log')).read_text(errors='replace')
    assert 'API 2.3.2' in log and 'driver 0.9.8' in log and 'COMPLETE' in log
    assert {(r['id'],r['state']) for r in records if r['id']==key}>={(key,'before'),(key,'after'),(key,'running')}
    for filename,expect in success['files'].items():assert sha(folder/filename)==expect
    model=s['model'];ds=model.split('_')[0];cfg=doc['expected']
    src=sorted((root/'quantization'/model).glob('*/complete.json'))[-1]
    assert success['model_sha256']==read(src)['rknn_sha256']==cfg['models'][model]
    assert success['binary_sha256']==cfg['binary_sha256']
    assert success['matrix_sha256']==cfg['matrix_sha256']
    assert success['order_sha256']==cfg['orders'][ds+'_'+s['split']]
    assert summ['classes']==(4 if ds=='belt' else 6)
    n=int(s['count']);phase=s['phase']
    assert n==summ['count'] and summ['mode']==s['mode'] and phase==summ['task'] and summ['warmup']==int(s['warm'])
    order=[x['image'] for x in rows(root/'data'/ds/('order_'+s['split']+'.csv'))]
    assert hashlib.sha256(''.join(x+'\n' for x in order).encode()).hexdigest()==success['order_sha256']
    if phase in ('call','micro'):
        cr=rows(folder/'calls.csv')
        assert [int(x['call']) for x in cr]==list(range(n)) and all(float(x['wall_ms'])>0 for x in cr)
    else:
        frames=rows(folder/'frames.csv')
        assert [int(x['seq']) for x in frames]==list(range(n))
        assert [x['image'] for x in frames]==[order[i%len(order)] for i in range(n)]
        good=[x for x in frames if x['status']=='1']
        drops=[x for x in frames if x['status']=='2']
        assert len(good)+len(drops)==n and len(good)==checks['completed'] and len(drops)==checks['replaced']
        assert all(float(x['end_ms'])>=float(x['start_ms'])>=float(x['arrival_ms']) for x in good)
        if phase!='stream':
            assert not drops and n==len(order)
            assert digestmap(folder)==read(folder/'text_hashes.json')
            assert {Path(k).stem for k in order}==set(read(folder/'text_hashes.json'))
        if phase!='predict':
            other=record_path(base_id(model,s['split'],'u8_nhwc' if phase=='check' else s['mode']))
            previous={x['image']:x for x in rows(other/'frames.csv')}
            bad=sum(x['det_hash']!=previous[x['image']]['det_hash'] for x in good)
            assert bad==checks['detection_hash_mismatches']
            if phase!='stream':
                obs=read(folder/'text_hashes.json');ref=read(other/'text_hashes.json')
                mismatch=sum(v!=ref[k] for k,v in obs.items())
                assert mismatch==checks['text_mismatches']
            if phase=='check':
                dif=sum(x['raw_sha256']!=previous[x['image']]['raw_sha256'] for x in good)
                assert dif==checks['raw_mismatches'] and sum(int(x['changed']) for x in good)==checks['changed']
                assert checks['equivalent']==(dif==0 and bad==0 and mismatch==0 and checks['changed']==0)
            else:assert bad==0 and (phase=='stream' or mismatch==0)
        if phase=='stream':
            assert all(int(x['queue_on_arrival'])<=1 for x in frames) if s['policy']=='latest' else not drops
            assert all(x['drop_ms']==frames[int(x['seq'])+1]['arrival_ms'] for x in drops)
            assert all(abs(float(x['scheduled_ms'])-i*1000/int(s['hz']))<1e-6 for i,x in enumerate(frames))
    verify[key]=dict(passed=True,at=utc(),sha256=sha(folder/'successful.json'),batch=batch)
    summary.append(dict(id=key,**checks))
for key in ids:
    folder=staged/'raw'/key;out=base/'raw'/key
    if out.exists():assert sha(out/'successful.json')==verify[key]['sha256']
    else:shutil.copytree(folder,out)
    (out/'verified.json').write_text(json.dumps(verify[key],indent=2))
receipt=dict(at=utc(),sha256=expected,restored=restored,observations=len(records),max_soc_mC=max(int(x['soc_mC']) for x in records),ids=ids,checks=summary)
(base/(batch+'.verified.json')).write_text(json.dumps(receipt,indent=2))
print('VERIFIED',batch,len(ids),len(records),'clocks restored',restored['restored'],'max mC',receipt['max_soc_mC'])
for s in summary:
    if 'equivalent' in s:print(s)
