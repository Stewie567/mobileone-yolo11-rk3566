"""Reconstruct the chain from locked training inputs to the compiler operator table."""
from stat_common import *
import argparse,sys,re,os
def compiler_table(log,model):
    # Stop at the end of the compiler table. No theoretical cycle counts enter any timing table.
    rows=[];indices=[]
    for line in log.read_text(encoding='utf8',errors='replace').splitlines():
        if 'OpType' in line and 'DataType' in line and 'FullName' in line:
            if rows:break
            indices.append(len(rows));continue
        if not indices:continue
        body=line.split('] ',1)[-1].strip()
        if body.startswith('----'):
            if rows:break
            continue
        if not body:continue
        parts=body.split(maxsplit=8)
        require(len(parts)==9 and parts[0].isdigit(),'compiler table row',model,body)
        i,op,dtype,target,inputs,outputs,cycles,rw,name=parts
        require(int(i)==len(rows),'order',model,i)
        rows.append(dict(model=model,index=int(i),op=op,dtype=dtype,target=target,inputs=inputs,outputs=outputs,node=name))
    require(len(rows)>40 and rows[0]['op']=='InputOperator' and sum(r['op']=='OutputOperator' for r in rows)==9,'graph signature',model)
    return rows
def inspect_trained(tag):
    d=ROOT/'training'/tag
    w=d/'weights/last.pt'
    a=read_json(d/'start.json')
    done=read_json(d/'complete.json')
    ident=read_json(d/'identity.json')
    params=read_json(ROOT/'protocol/train.json')
    require(not done['smoke'] and done['last_sha256']==sha(w) and done['epoch']==100 and done['tag']==tag,'checkpoint')
    belt=tag.startswith('belt_')
    if belt:
        params=read_json(ROOT/'protocol/PA_training.json')['train']
        require(read_json(d/'mosaic_closed.json')['zero_based_epoch']==90,'closure')
        require(read_json(d/'transfer.json')['sha256']==read_json(ROOT/'protocol/PA_training.json')['coco'],'COCO')
    require(a['transferred']==({'M':1595328,'Y':2546000}[tag[-1]] if belt else 0) and a['start_epoch']==0 and a['deterministic'] and not a['tf32'],'initialization')
    require(ident['frozen']==sha(ROOT/'protocol/frozen.json') and done['identity']==sha(d/'identity.json'),'source identity')
    for k in ['epochs','imgsz','seed','nbs','batch','amp','optimizer','lr0','lrf','momentum','weight_decay','warmup_epochs','patience','cos_lr','conf','iou','max_det','workers','pretrained','mosaic','mixup','fliplr','flipud','degrees','erasing','scale','translate','copy_paste','hsv_h','hsv_s','hsv_v','deterministic']:
        require(a['settings'][k]==params[k],'parameter',tag,k,a['settings'][k])
    for sp in ['train','val']:
        ds=read_json(ROOT/'data'/project(tag)/'audit.json')['splits'][sp]
        info=a['dataloaders'][sp]
        active=belt and sp=='train'
        if active:
            require('RandomHSV' in [v['name'] for v in info['transforms']],'training transforms')
        else:require(info['transforms']==['LetterBox','Format'],'inference transforms')
        require(info['augment']==active and info['images']==ds['images'] and info['boxes']==ds['boxes']-ds['duplicate_boxes'],'loader',tag,sp)
    require(done['results_sha256']==sha(d/'results.csv') and done['log_sha256']==sha(d/'epochs.jsonl'),'training records')
    logs=[json.loads(line) for line in (d/'epochs.jsonl').read_text().splitlines()]
    rows=read(d/'results.csv')
    require(len(logs)==len(rows)==100 and logs[-1]['sha256']==done['last_sha256'],'last')
    restart={}
    for path in sorted(d.glob('restart_*.json')):
        resumed=read_json(path)
        source=resumed['start_epoch']
        require(0<source<100 and source not in restart and resumed['dataloaders']==a['dataloaders'],'resume data')
        require(resumed['parameters']==a['parameters'] and resumed['deterministic'] and not resumed['tf32'],'resume model')
        for key in params:
            if key not in ('device',):require(resumed['settings'][key]==a['settings'][key],'resume parameters',key)
        restart[source]=resumed['start_utc']
    history=[]
    for i,(entry,metric) in enumerate(zip(logs,rows),1):
        require(int(metric['epoch'])==entry['epoch']==i==entry['epoch0']+1 and entry['batch']==16 and entry['accumulate']==1,'epoch',tag,i)
        require(entry['updates']==i*((a['dataloaders']['train']['images']+15)//16),'updates',tag,i)
        history.append(dict(training=tag,segment=1+sum(s<i for s in restart),**{('segment_elapsed_s' if k=='time' else k):v for k,v in metric.items() if not k.startswith('metrics/')},updates=entry['updates'],peak_gpu_bytes=entry['peak_gpu_bytes'],saved=entry['time'],sha256=entry['sha256']))
    exp=ROOT/'export'/tag
    ref=read_json(exp/'reference/reference.json')
    out=read_json(exp/'v1/complete.json')
    require(out['epoch']==ref['epoch']==100 and ref['checkpoint']==out['checkpoint']==done['last_sha256'],'terminal export')
    require(list(done['classes'].values())==class_names(project(tag)),'export class map')
    require(sha(exp/'v1'/out['onnx'])==out['onnx_sha256'] and out['opsets']['ai.onnx']==18 and len(out['outputs'])==9,'ONNX')
    for f,h in out['external'].items():require(sha(exp/'v1'/f)==h,'external parameters')
    require(list(out['outputs'].values())==[[1,k,g,g] for g in (80,40,20) for k in [64,len(done['classes']),1]],'head shape')
    comparisons=[];audit={}
    if 'numeric_review' in out:
        file=exp/'v1/numeric_review.json'
        note=read_json(file)
        require(out['numeric_review']==sha(file) and note['passed'] and note['onnx_sha256']==out['onnx_sha256'],'secondary review',tag)
        audit={(v['sample'],v['index']):v for v in note['raw_flagged']}
        require(all(c.get('label_diff',0)==c.get('mask_diff',0)==0 for s in note['all_samples'] for c in s['checks']),'candidate changes')
    for name,check in [('fold',ref['fold_check']),('export_loader',out['compatibility']),('onnx',out['onnx_check'])]:
        require(len(check)==3 and all(len(k['delta'])==9 for k in check),'reference coverage')
        for j,k in enumerate(check):
            require(k['image']==read(ROOT/'data'/project(tag)/'calibration.csv')[j]['image'],'reference image')
            for z,v in enumerate(k['delta']):
                reviewed=audit.get((j,z)) if name=='onnx' else None
                if reviewed:
                    require(z%3 and v['max_abs']<1e-6 and max(reviewed['reference_max'],reviewed['runtime_max'])<.001 and reviewed['fp64_sigmoid_rel']<.002,'numerical review')
                else:require(v['rel_l2']<(.002 if name=='onnx' else .001),'numerical mismatch')
                comparisons.append(dict(training=tag,check=name,calibration_index=j,output_index=z,output=list(out['outputs'])[z],**v,
                              secondary=int(bool(reviewed)),fp64_sigmoid_rel=reviewed['fp64_sigmoid_rel'] if reviewed else None,
                              reference_max=reviewed['reference_max'] if reviewed else None,runtime_max=reviewed['runtime_max'] if reviewed else None))
    meta=dict(training=tag,dataset=project(tag),classes='|'.join(done['classes'].values()),parameters=a['parameters'],start=a['start_utc'],end=done['end'],epochs=done['epoch'],
              seed=params['seed'],transferred=a['transferred'],batch=params['batch'],updates=done['updates'],train_boxes=a['dataloaders']['train']['boxes'],warn_only=int(a['warn_only']),
              resumptions=len(restart),resumed_after='|'.join(map(str,restart)),resumed_at='|'.join(restart.values()),
              initial_state=a['initial_state'],last_sha256=done['last_sha256'],ema_sha256=done['ema_sha256'],epoch_log_sha256=done['log_sha256'],
              manifest_sha256=sha(ROOT/'data'/project(tag)/'manifest.csv'),config_sha256=sha(ROOT/'protocol/configs'/(tag+'.yaml')),train_code_sha256=ident['script'],export_code_sha256=out['code'],settings_sha256=sha(ROOT/('protocol/PA_training.json' if belt else 'protocol/train.json')),
              mobile_blocks=ref['mobileone_blocks'],folded=ref['folded'],single_path=ref['already_single'],opset=18,outputs=9,onnx_sha256=out['onnx_sha256'],external='|'.join(out['external'].values()),exporter_sha256=out['exporter'])
    return meta,history,comparisons
def extract(partial=False):
    base=ROOT/'records/models'
    meta=[];epochs=[];errors=[];registry=[];layers=[];byds={};cal=[]
    for tag in dict.fromkeys(s['training'] for s in models()):
        if partial and not (ROOT/'export'/tag/'v1/complete.json').exists():continue
        row,hist,checks=inspect_trained(tag)
        meta.append(row);epochs.extend(hist);errors.extend(checks)
    ready={x['training']:x for x in meta}
    for s in models():
        m=s['model'];v=s['variant'];ds=project(m);tag=s['training']
        paths=sorted((ROOT/'quantization'/m).glob('*/complete.json'))
        if partial and not paths:continue
        require(len(paths)==1,'unique accepted conversion',m)
        p=paths[0].parent;doc=read_json(paths[0])
        x=read_json(p/'exit.json')
        require(x['exit']==0 and x['log_sha256']==sha(p/'build.log'),'compiler exit')
        require(doc['checkpoint']==ready[tag]['last_sha256'] and doc['onnx']==ready[tag]['onnx_sha256'] and '|'.join(doc['external'].values())==ready[tag]['external'],'export link')
        require(doc['rknn_sha256']==sha(p/(m+'.rknn')) and doc['calibration']==int(s['calibration']),'file')
        cfg=doc['cfg'];require(cfg['mean_values']==[[0,0,0]] and cfg['std_values']==[[255,255,255]] and cfg['target_platform']=='rk3566' and doc['versions']['rknn-toolkit2']=='2.3.2','settings')
        require((v=='FP')==('quantized_dtype' not in cfg),'FP flag')
        if v!='FP':
            require(cfg['quantized_dtype']=='w8a8' and cfg['quantized_method']=='channel' and cfg['quantized_algorithm']==('mmse' if v=='MMSE' else 'normal'),'quantization mode')
            dataset=read_json(p/'inputs.json')
            require(len(dataset)==len({q['rgb_sha256'] for q in dataset})==500 and all(q['split']=='train' for q in dataset),'calibration set')
            require((p/'dataset.txt').read_text().splitlines()==[r['path'] for r in dataset],'actual calibration files')
            expected=read(ROOT/'data'/ds/'calibration.csv')
            require(all(all(r[k]==z for k,z in e.items()) for e,r in zip(expected,dataset)),'manifest calibration')
            sig=[{k:q[k] for k in ['index','sha256','png_sha256','rgb_sha256']} for q in dataset]
            require(hashlib.sha256(''.join(t['rgb_sha256'] for t in sig).encode()).hexdigest()==doc['image_hashes_sha256'],'RGB hashes')
            if ds not in byds:
                byds[ds]=sig;cal.extend(dict(dataset=ds,**r) for r in sig)
            require(sig==byds[ds],'calibration mismatch')
        prefix=doc.get('prefix',[])
        if v.startswith('H'):
            expect=read_json(ROOT/'protocol/boundaries.json')['boundaries']['MobileOne_Hybrid-'+v[-1]]
            require(prefix==expect and len(prefix)==[1,2,4,6,8,10][int(v[-1])-1],'hybrid prefix')
            custom=(p/(m+'.quantization.cfg')).read_bytes()
            old=(p/(tag+'.quantization.cfg')).read_bytes().split(b'\n',1)[1]
            require(custom==('custom_quantize_layers:\n'+''.join('    '+n+': float16\n' for n in prefix)).encode()+old,'unchanged calibration parameters')
        ops=compiler_table(p/'build.log',m);layers.extend(ops)
        registry.append(dict(model=m,training=tag,variant=v,attempt=p.name,compiled=doc['compiled'],end=doc['end'],toolkit=doc['versions']['rknn-toolkit2'],
               target=cfg['target_platform'],algorithm=cfg.get('quantized_algorithm','off'),requested_fp16='|'.join(prefix),prefix_nodes=len(prefix),endpoint=prefix[-1] if prefix else '',
               calibration=doc['calibration'],diagnostics=doc['diagnostics'],bytes=doc['bytes'],last_sha256=doc['checkpoint'],onnx_sha256=doc['onnx'],rknn_sha256=doc['rknn_sha256'],
               calibration_rgb_sha256=doc['image_hashes_sha256'] if v!='FP' else '',compiler_log_sha256=x['log_sha256'],code_sha256=doc['code'],topology_sha256=sha(p/'topology.json'),
               requested_cfg_sha256=sha(p/(m+'.quantization.cfg')) if prefix else '',exit=x['exit']))
    for fn,data in [('training',meta),('epochs',epochs),('head_checks',errors),('models',registry),('operators',layers),('calibration_inputs',cal)]:
        if data:save(base/(fn+'.csv'),data)
    print(len(meta),'endpoints',len(epochs),'epochs',len(registry),'compiled models',len(layers),'operator records')
def make(output=ROOT/'results'):
    base=ROOT/'records/models'
    reg=read(base/'models.csv');ops=groupby(read(base/'operators.csv'),['model'])
    endpoint={x['training']:x for x in read(base/'training.csv')}
    hist=groupby(read(base/'epochs.csv'),['training'])
    require(set(endpoint)=={x['training'] for x in models()} and [r['model'] for r in reg]==[x['model'] for x in models()],'inventory')
    for t,meta in endpoint.items():
        h=hist[t,];require([int(row['epoch']) for row in h]==list(range(1,101)) and h[-1]['sha256']==meta['last_sha256'],'endpoint digest')
    runs=read(ROOT/'records/board/runs.csv');attr=groupby(read(ROOT/'records/board/tensor_attributes.csv'),['model'])
    contracted=[];cross=[]
    for r in reg:
        m=r['model'];t=r['training'];k=endpoint[t];data=ops[m,]
        require(r['last_sha256']==k['last_sha256'] and r['onnx_sha256']==k['onnx_sha256'],'source link')
        require([int(x['index']) for x in data]==list(range(len(data))),'layer table')
        ms=[x for x in runs if x['model']==m]
        require(ms and {x['model_sha256'] for x in ms}=={r['rknn_sha256']},'board link')
        fmt=[q['attribute'].split()[4] for q in attr[m,]]
        require(len(fmt)==11,'IO')
        dtypes=Counter(q['dtype'] for q in data)
        conv=[q for q in data if q['op'].startswith('Conv')]
        contracted.append(dict(model=m,training=t,variant=r['variant'],prefix_nodes=r['prefix_nodes'],endpoint=r['endpoint'],size_bytes=r['bytes'],
            entries=len(data),fp16_entries=dtypes['FLOAT16'],int8_entries=dtypes['INT8'],other_entries=len(data)-dtypes['FLOAT16']-dtypes['INT8'],
            fp16_conv=sum(q['dtype']=='FLOAT16' for q in conv),int8_conv=sum(q['dtype']=='INT8' for q in conv),convs=len(conv),runtime_input=fmt[0],native_input=fmt[1],
            runtime_outputs='|'.join(fmt[2:]),runs=len(ms)))
        for s in ms:
            key=s['id']
            cross.append(dict(id=key,dataset=k['dataset'],split=s['split'],phase=s['phase'],model=m,mode=s['mode'],rep=s['rep'],training=t,
                          manifest_sha256=k['manifest_sha256'],epoch=k['epochs'],last_sha256=k['last_sha256'],onnx_sha256=k['onnx_sha256'],compiler_log_sha256=r['compiler_log_sha256'],
                          rknn_sha256=r['rknn_sha256'],binary_sha256=s['binary_sha256'],evidence_sha256=s['evidence_sha256'],order_sha256=s['order_sha256'],
                          stats='accuracy_tables.py' if s['phase']=='predict' else ('accuracy_tables.py|timing_tables.py' if s['phase']=='check' else 'timing_tables.py')))
    require(len(cross)==len({x['id'] for x in cross})==244,'lineage')
    save(output/'deployment.csv',contracted)
    save(output/'lineage.csv',cross)
    print('Verified',len(cross),'run identities')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--collect',action='store_true')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    p.add_argument('--trial',default='')
    a=p.parse_args()
    if a.trial:
        for p in sorted((ROOT/'smoke'/a.trial/'quantization').glob('*/a2/build.log')):
            data=compiler_table(p,p.parts[-3])
            print(p.parts[-3],len(data),Counter(r['dtype'] for r in data))
    else:
        if a.collect:extract(a.partial)
        if not a.partial:make(a.output)
