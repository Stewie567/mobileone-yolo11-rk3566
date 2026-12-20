"""Workbook source columns and paired contrasts. Preserve the release order of conditions."""
from collections import defaultdict
from statistics import mean,stdev
import csv,gzip,math
import replay
from stat_common import save
def csvread(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8-sig',newline='') as sf:
        return list(csv.DictReader(sf))
def check(a,b,k=None):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-8),(k,a,b)
def ind(rows,key):
    ix={x[key]:x for x in rows}
    assert len(ix)==len(rows)
    return ix
def typed(v):
    if v is None or v=='': return None
    try:
        a=float(v)
        return int(a) if a.is_integer() else a
    except (ValueError,TypeError):
        return str(v)
def normal(x):
    out={k:typed(v) for k,v in x.items()}
    if 'id' in out: del out['id']
    if 'policy' in out: out['policy']={'fifo':'FIFO','latest':'Latest','none':'None'}[x['policy']]
    if 'mode' in out: out['mode']=routes[x['mode']]
    if 'model' in out:out['model']=names[x['model']]
    return out
def rawrows(rows):
    return [r for r in rows if r['model'].startswith('belt_') and r.get('split','test')=='test']
names={f'belt_{x}_{y}':('$-'+y).replace('$',{'M':'MobileOne','Y':'YOLO11n'}[x]) for x in ['M','Y'] for y in ['Normal','MMSE','FP']}
for i in range(1,7):names[f'belt_M_H{i}']=f'Hybrid-{i} (H{i})'
routes=dict(u8_nhwc='Default',f16_bind_lut='Bound LUT',f16_pass_lut='Pass LUT',f16_pass_scalar='Pass scalar',u8_nchw='UINT8 NCHW',f16_nhwc='FP16 NHWC',f32_nhwc='FP32 NHWC')
order=['Contrasts','Queue','Load','Accuracy','Classes','Builds','Candidates','Calls','Processing','Input','Input API','Equivalence','Replay','Frames']
def run(results):
    out=defaultdict(list)
    for protocol,base,nim,gt in [('Familiar',results/'familiar',310,800),('Held-out',results/'held-out',222,448)]:
        p=protocol[0]
        read=lambda key:csvread(base/(key+'.csv'))
        def add(tab,r):
            row={'protocol':protocol,**r}
            out[tab].append(row)
            return row
        default=lambda k:[r for r in rawrows(read(k)) if r['mode']=='u8_nhwc' and r['source']=='rk' and r['scope']=='all']
        retained=ind([r for r in read('retained_scores') if r['id'].startswith('predict_belt_')],'model')
        classes=[x for x in default('per_class')]
        assert len(classes)==48
        for raw in classes:
            x=normal(raw)
            x['name']=dict(block='Material block',foreign='Foreign object',hole='Hole',crack='Crack')[x['name']]
            add('Classes',x)
        for raw in default('accuracy'):
            ret=retained[raw['model']]
            x=normal({**raw,**ret})
            sel=[r for r in classes if r['model']==raw['model']]
            assert len(sel)==4 and x['images']==nim and x['gt']==gt and x['pred']==int(raw['pred'])
            for field in ['P','R','AP50','AP5095','coco_AP50','coco_AP5095']:check(x[field],mean(float(r[field]) for r in sel))
            for field in ['pred','gt']:check(x[field],sum(int(r[field]) for r in sel))
            x.update(fp=x['pred25']-x['tp25'],fn=gt-x['tp25'],precision=x['tp25']/x['pred25'],recall=x['tp25']/gt)
            x['f1']=2*x['tp25']/(gt+x['pred25'])
            add('Accuracy',x)
        for raw in rawrows(read('deployment')):
            x=normal(raw)
            assert x['fp16_conv']+x['int8_conv']==x['convs']
            x['output']=raw['runtime_outputs'].split('|')[0]
            assert len(set(raw['runtime_outputs'].split('|')))==1
            add('Builds',x)
        for a,b in [('call_runs','Calls'),('process_runs','Processing'),('input_runs','Input'),('micro_runs','Input API'),('equivalence','Equivalence')]:
            rr=rawrows(read(a))
            for i,raw in enumerate(rr,1):
                x=normal(raw)
                if b=='Input':
                    x['run']=f'{p}I{i:02}'
                if b in ('Input','Processing'):
                    check(x['total_ms'],sum(x[k] for k in 'preprocess_ms prepare_ms input_api_ms run_ms get_ms post_ms cleanup_ms'.split()))
                    check(x['input_ms'],x['prepare_ms']+x['input_api_ms'])
                if b=='Equivalence':
                    eq=x['equivalent']==1
                    assert eq==(x['mode']!='UINT8 NCHW')
                    x['exact']='Yes' if eq else 'No'
                add(b,x)
        for raw in read('score_probes'):
            if raw['model'] not in names: continue
            x=normal(raw)
            add('Candidates',dict(model=x['model'],sample='Training probes',images=x['images'],cells=x['cells'],passed=x['accepted_cells'],frac=x['accepted_cells']/x['cells'],tied=x['highest_tied']))
        if p=='F':
            for raw in read('candidates'):
                x=normal(raw)
                check(x['nms_after_sum'],retained[raw['model']]['pred'])
                check(x['workpoint_kept_sum'],retained[raw['model']]['pred25'])
                add('Candidates',dict(model=x['model'],sample='Test',images=x['images'],cells=x['grid_positions'],passed=x['nms_before_sum'],frac=x['nms_before_sum']/x['grid_positions'],tied=x['top_class_ties_sum']))
        replaypath=base
        ledger=ind(csvread(replaypath/'replay_runs.csv'),'id')
        rawruns=ind(read('stream_runs'),'id')
        expected=csvread(replaypath/'replay_conditions.csv')
        tr=read('event_trace')
        assert len(ledger)==78 and len(tr)==28080 and len(expected)==26
        ev=defaultdict(list)
        for frame in tr:ev[frame['id']].append(frame)
        assert set(ev)==set(ledger)==set(rawruns)
        for num,summary in enumerate(expected,1):
            key=f'{p}{num:02}'
            runs=sorted([r for r in ledger.values() if all(r[k]==summary[k] for k in replay.IDENTITY)],key=lambda r:int(r['rep']))
            assert [int(x['rep']) for x in runs]==[1,2,3]
            qr=add('Queue',dict(condition=key,**normal(summary)))
            rr=[]
            for run in runs:
                rid=run['id']
                tag=key+'-'+run['rep']
                x=normal({**rawruns[rid],**run})
                x.update(run=tag,condition=key)
                x['unfinished']=x['arrivals']-x['window_completed']-x['replaced']
                timeend=1000*x['duration']
                frames=ev[rid]
                data=[]
                for i,record in enumerate(frames):
                    z=normal(record)
                    assert z['seq']==i
                    z['run']=tag
                    z['image_id']=p+'-'+z['image_id'].removeprefix('bt')
                    assert z['state'] in ('timely','late','replaced')
                    if z['state']=='replaced':
                        assert z['start_ms']==z['end_ms']==z['response_ms']==z['wait_ms']==z['service_ms']==None
                        assert z['replacement_ms']<timeend
                    else:
                        assert z['replacement_ms']==None
                        check(z['response_ms'],z['end_ms']-z['arrival_ms'])
                        check(z['response_ms'],z['service_ms']+z['wait_ms'])
                        assert (z['state']=='timely')==(z['response_ms']<=100)
                    assert z['arrival_ms']<timeend
                    check(z['scheduled_ms'],1000*i/x['hz'])
                    assert z['unmatched_timely']+z['timely_matches']==z['timely_predictions']
                    assert z['timely_matches']==z['reference_matches']*(z['state']=='timely')
                    data.append(z)
                    add('Frames',z)
                complete=[z for z in data if z['state']!='replaced']
                x['waiting']=sum(z['start_ms']>=timeend for z in complete)
                check(len(data),x['arrivals'])
                check(len(complete),x['completed'])
                check(sum(z['start_ms']<timeend for z in complete),x['started_in_window'])
                check(sum(z['end_ms']<timeend for z in complete),x['window_completed'])
                for t in (50,100):check(sum(z['response_ms']<=t for z in complete),x[f'by{t}'])
                for attr in ('service_ms','response_ms','wait_ms'):check(mean(z[attr] for z in complete),x[attr])
                for percentile in (50,95,99):check(replay.quantile([z['response_ms'] for z in complete],percentile),x[f'response_p{percentile}_ms'])
                for a,b in [('annotations','annotations'),('reference_matches','tp25_all_if_processed'),('timely_matches','tp25_by100'),('unmatched_timely','unmatched25_by100'),('timely_predictions','pred25_by100')]:
                    check(sum(z[a] for z in data),x[b])
                for st,k in [('replaced','tp25_replaced_reference'),('late','tp25_late')]:
                    check(sum(z['reference_matches'] for z in data if z['state']==st),x[k])
                x['balance']=x['tp25_all_if_processed']-x['tp25_by100']-x['tp25_late']-x['tp25_replaced_reference']
                assert x['balance']==0
                rr.append(add('Replay',x))
            for k in replay.COUNTS:check(sum(x[k] for x in rr),qr[k],k)
            for k in replay.CONDITION:
                check(mean(x[k] for x in rr),qr[k],k)
                check(stdev(x[k] for x in rr),qr[k+'_sd'],k)
            for k in ['unfinished','waiting']:qr[k]=sum(x[k] for x in rr)
            qr['balance']=sum(x['balance'] for x in rr)
        if p=='F':
            validation=read('validation_runs')
            for raw in read('validation_load_inputs'):
                xx=normal(raw)
                sample=sorted([x for x in validation if (x['model'],x['mode'])==(raw['model'],raw['mode'])],key=lambda r:int(r['rep']))
                assert len(sample)==3 and all(int(z['count'])==326 for z in sample)
                xx.update({f't{j}':float(z['service_ms_mean']) for j,z in enumerate(sample,1)})
                check(xx['S_ms'],mean(xx['t'+str(j)] for j in range(1,4)))
                check(xx['rho_val'],xx['rate_hz']*xx['S_ms']/1000)
                check(xx['capacity_fraction'],min(1,1/xx['rho_val']))
                check(xx['nominal_images_s'],1000/xx['S_ms'])
                add('Load',xx)
        sets=[
            ('C1','Input',{},['Default','Bound LUT'],'total_ms input_ms total_p95_ms preprocess_ms prepare_ms input_api_ms run_ms get_ms post_ms cleanup_ms prepare_cpu_ms input_cpu_ms by50_pct by100_pct'),
            ('C2','Replay',dict(hz=20,duration=12,policy='FIFO'),['Default','Bound LUT'],'window_ips response_p95_ms by50_pct by100_pct wait_ms service_ms response_ms response_p99_ms window_completed started_in_window waiting unfinished max_queue drain_ms completed_pct timely_annotation_pct'),
            ('C3','Replay',dict(hz=30,duration=12,mode='Bound LUT'),['FIFO','Latest'],'response_p95_ms by100_pct window_ips timely_annotation_pct by50_pct replaced_pct completed_pct service_ms wait_ms response_ms response_p99_ms window_completed started_in_window drain_ms annotations tp25_by100 tp25_late tp25_replaced_reference unmatched25_by100')]
        contrasts=[]
        for code,tab,select,compare,items in sets:
            a,b=[sorted([r for r in out[tab] if r['protocol']==protocol and r['model']=='Hybrid-6 (H6)' and r['policy' if code=='C3' else 'mode']==label and all(r[k]==v for k,v in select.items())],key=lambda rr:rr['rep']) for label in compare]
            assert len(a)==len(b)==3
            for metric in items.split():
                x=dict(code=code,tab=tab,metric=metric,ref=compare[0],test=compare[1])
                for prefix,rows in [('ref',a),('test',b)]:
                    x[prefix+'key']='|'.join(r['run'] for r in rows)
                    vals=[r[metric] for r in rows]
                    x[prefix+'mean']=mean(vals)
                    x[prefix+'sd']=stdev(vals)
                    for j,v in enumerate(vals,1):x[prefix+str(j)]=v
                ds=[r[metric]-q[metric] for q,r in zip(a,b)]
                x['delta']=mean(ds)
                x['sd']=stdev(ds)
                for j,d in enumerate(ds,1):x[f'diff{j}']=d
                contrasts.append(add('Contrasts',x))

    assert len(out['Frames'])==56160 and len(out['Replay'])==156
    order.insert(-1,'Replay classes')
    for v in out['Candidates']:v['candidates_per_image']=v['passed']/v['images']
    for v in out['Load']:
        for policy in ('FIFO','Latest'):
            sub=[r for r in out['Queue'] if r['protocol']=='Familiar' and r['mode']==v['mode'] and r['model']==v['model'] and r['duration']==12 and r['hz']==v['rate_hz'] and r['policy']==policy]
            assert len(sub)==1
            v[policy+'_key']=sub[0]['condition']
            v[policy+'_share']=sub[0]['started_pct']/100
            v[policy+'_residual']=(v[policy+'_share']-v['capacity_fraction'])*100
            v[policy+'_abs']=abs(v[policy+'_residual'])
    errs=[x[k] for x in out['Load'] for k in ('FIFO_abs','Latest_abs')]
    save(results/'validation_errors.csv',[dict(conditions=len(errs),mean_absolute_pp=mean(errs),max_absolute_pp=max(errs))])
    allclass=csvread(results/'familiar/replay_classes.csv')
    for row in out['Queue']:
        if row['protocol']!='Familiar':continue
        rows=[normal(z) for z in allclass if all(normal(z)[k]==row[k] for k in replay.IDENTITY)]
        assert len(rows)==4
        for r in rows:
            x={'protocol':row['protocol'],'condition':row['condition'],**{k:r[k] for k in replay.IDENTITY}}
            x['name']=dict(block='Material block',foreign='Foreign object',hole='Hole',crack='Crack')[r['name']]
            for k in r:
                if k.endswith('_sum'):x[k[:-4]]=r[k]
            x['timely_annotation_pct']=x['tp25_by100']/x['annotations']*100
            check(x['timely_annotation_pct'],r['timely_annotation_pct_mean'])
            x['balance']=x['tp25_all_if_processed']-x['tp25_late']-x['tp25_replaced_reference']-x['tp25_by100']
            assert not x['balance']
            out['Replay classes'].append(x)
        for k in ('annotations','tp25_all_if_processed','tp25_by100','tp25_late','tp25_replaced_reference','unmatched25_by100','annotations_by100','annotations_late','annotations_replaced'):
            check(row[k],sum(z[k+'_sum'] for z in rows))

    for k in order:
        save(results/'sheets'/(k+'.csv'),out[k])
