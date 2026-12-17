"""Validate local pulls and retain a de-identified, replayable measurement ledger."""
from stat_common import *
import re,argparse

def copy_records(allow_partial=False):
    board=ROOT/'board'
    dest=ROOT/'records/board'
    plans=matrix()
    all_ids={s['id'] for s in plans}
    require(len(all_ids)==len(plans)==244,'matrix')
    done={x.parent.name for x in (board/'raw').glob('*/verified.json')}
    require(done<=all_ids and (allow_partial or done==all_ids),'unverified or unexpected',done^all_ids)
    ids={};orders=[];runs=[];raw=defaultdict(list);health=[];batches=[];attrs={};expected=read_json(ROOT/'qa/smoke_gate.json')['binary'] if (ROOT/'qa/smoke_gate.json').exists() else None
    for ds,split in [('belt','test'),('neu','test'),('neu','val')]:
        mapping=ids_for(ds,split);ids[ds,split]=mapping
        samples=read(ROOT/'data'/ds/('order_'+split+'.csv'))
        require({x['image'] for x in samples}==set(mapping),'order')
        for i,x in enumerate(samples):
            require(int(x['index'])==i,'image order')
            orders.append(dict(dataset=ds,split=split,seq=i,image_id=mapping[x['image']],group=x['group'],sha256=x['sha256'],label_sha256=x['label_sha256']))
    for s in plans:
        key=s['id'];phase=s['phase'];model=s['model'];ds=project(model)
        if key not in done:continue
        d=board/'raw'/key
        k=read_json(d/'successful.json');v=read_json(d/'verified.json');sm=read_json(d/'summary.json');check=read_json(d/'checks.json')
        require(v['passed'] and v['sha256']==sha(d/'successful.json') and k['id']==key and k['exit']==0 and check['checked'],'validation',key)
        if expected:require(expected==k['binary_sha256'],'binary')
        require(k['matrix_sha256']==sha(ROOT/'protocol/matrix.csv'),'locked plan')
        for name,h in k['files'].items():require(sha(d/name)==h,'changed file',name)
        batch=k['batch'];logs=board/'received'/batch/'logs'/batch
        if batch not in [u['batch'] for u in batches]:
            restores=read_json(logs/'restored.json')
            require(restores['restored'] and restores['before']==restores['after'],'governor restore')
            batches.append(dict(batch=batch,runner_sha256=read_json(logs/'launch.json')['runner'],restored=1,
                 original_governors='|'.join(restores['before'].values()),restored_governors='|'.join(restores['after'].values()),
                 completed=read_json(logs/'complete.json')['at'],restored_at=restores['at']))
            for h in read(logs/'telemetry.csv'):
                require(h['id'] in done and list(map(int,[h['cpu_khz'],h['npu_hz'],h['dram_hz']]))==[1800000,900000000,1056000000],'clocks')
                health.append(dict(batch=batch,**h))
        log=logs/(key+'.log')
        require(sha(log)==k['log_sha256'],'log hash')
        logged=log.read_text(errors='replace')
        spec=[line for line in logged.splitlines() if line.startswith(('input ','native ','output '))]
        layout_errors=logged.count('Meet unsupported src layout for normalize: NCHW, only support NHWC src layout!')
        normalize_errors=logged.count('rknn_inputs_set, normalize error(-1)')
        errors=logged.count('E RKNN:')
        if s['mode']=='u8_nchw' and phase=='check':
            require(errors==layout_errors+normalize_errors and layout_errors==normalize_errors,'layout audit',key)
        else:require(errors==0,'RKNN error in primary run',key)
        require(len(spec)==11,'runtime tensor contract',key,spec)
        require(attrs.setdefault(model,spec)==spec,'changing tensor formats')
        kind='calls' if phase in ('call','micro') else 'frames'
        file=d/(kind+'.csv')
        readings=read(file)
        require(len(readings)==int(s['count'])==sm['count'],'sample size')
        cmd=' '.join(k['cmd'])
        require(re.fullmatch('[0-9A-Za-z_ ./-]+',cmd) and ':' not in cmd and not any(t.startswith(('/','..')) for t in k['cmd']),'command redaction')
        runs.append(dict(**s,batch=batch,start=k['start'],end=k['end'],exit=k['exit'],cmd=cmd,
                         layout_errors=layout_errors,normalization_errors=normalize_errors,runtime_warnings=logged.count('W RKNN:'),
                         **{name:k[name] for name in ['binary_sha256','model_sha256','matrix_sha256','order_sha256','log_sha256']},
                         **{name:sm[name] for name in ['preload_ms','setup_ms','init_ms','allocation_ms','binding_ms','wall_ms','images','classes']},
                         evidence_sha256=sha(file),receipt_sha256=sha(d/'successful.json'),**check))
        text=read_json(d/'text_hashes.json') if (d/'text_hashes.json').exists() else {}
        for r in readings:
            row={'id':key}
            if kind=='frames':
                name=r.pop('image')
                row['image_id']=ids[ds,s['split']][name]
                if phase!='stream':row['text_sha256']=text[Path(name).stem]
                if phase in ['predict','check']:
                    r={field:r[field] for field in ('seq','raw_sha256','det_hash','detections','elements','changed','max_abs','sum_abs')}
                elif phase in ['process','input']:
                    r={field:r[field] for field in ('seq','start_ms','end_ms','preprocess_ms','prepare_ms','input_api_ms','run_ms','get_ms','post_ms','cleanup_ms','total_ms','det_hash','detections','prepare_cpu_ms','input_cpu_ms')}
                else:
                    for field in ['elements','changed','max_abs','sum_abs','raw_sha256']:r.pop(field)
            row.update(r)
            raw[phase].append(row)
    require(len(runs)==len(done),'run count')
    save(dest/'runs.csv',runs)
    save(dest/'images.csv',orders)
    save(dest/'batches.csv',batches)
    save(dest/'telemetry.csv',health)
    save(dest/'tensor_attributes.csv',[dict(model=m,attribute=line) for m,spec in attrs.items() for line in spec])
    for phase,rr in raw.items():save(dest/(phase+'.csv.gz'),rr)
    print('Board',len(runs),'runs',len(health),'telemetry observations',len(attrs),'tensor signatures',{p:len(x) for p,x in raw.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    copy_records(p.parse_args().partial)
