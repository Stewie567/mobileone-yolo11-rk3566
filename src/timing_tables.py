"""Run-level timing reconstruction from the public, de-identified RK3566 ledger."""
import argparse
from stat_common import *
from bisect import bisect_right
STAGES=['preprocess_ms','prepare_ms','input_api_ms','run_ms','get_ms','post_ms','cleanup_ms']
PK=['phase','model','mode','split','hz','duration','policy']
PREFIX=['id',*PK,'rep']
def array(rows,k):
    v=np.asarray([float(r[k]) for r in rows])
    require(np.isfinite(v).all(),'nonfinite',k)
    return v
def descr(vals,metric):
    require(len(vals)>0,'no observations',metric)
    q=np.percentile(vals,[50,95,99],method='linear')
    return {metric+'_ms':avg(vals),**{f'{metric}_p{n}_ms':float(v) for n,v in zip([50,95,99],q)}}
def idhead(s):return {k:s[k] for k in PREFIX}
def setup(s):return {k:float(s[k]) for k in ('setup_ms','init_ms','allocation_ms','binding_ms','preload_ms')}
def call_measure(s,rows):
    n=int(s['count']);w=array(rows,'wall_ms')
    require([int(r['call']) for r in rows]==list(range(n)) and np.all(w>0),'call log')
    if s['phase']=='micro':
        c=array(rows,'thread_cpu_ms');require((c>=0).all() and int(s['warm'])==0,'thread time')
        return dict(**idhead(s),stable_n=n-1,first_wall_ms=float(w[0]),first_cpu_ms=float(c[0]),**descr(w[1:],'wall'),**descr(c[1:],'cpu'),cpu_over_wall_pct=100*avg(c[1:])/avg(w[1:]),**setup(s))
    return dict(**idhead(s),calls=n,**descr(w,'call'),**setup(s))
def stages(done):
    total=array(done,'total_ms')
    times=np.stack([array(done,k) for k in STAGES])
    require(np.all(times>=0) and np.all(total>0) and np.max(np.abs(times.sum(axis=0)-total))<1e-6,'stage totals')
    out={k:avg(v) for k,v in zip(STAGES,times)}
    out.update(**descr(total,'total'),input_ms=avg(times[1]+times[2]),prepare_cpu_ms=avg(array(done,'prepare_cpu_ms')),input_cpu_ms=avg(array(done,'input_cpu_ms')),other_ms=avg(total-times[3]),run_share_pct=100*avg(times[3])/avg(total))
    return out
def proc_measure(s,rows):
    n=len(rows)
    total=array(rows,'total_ms')
    require((array(rows,'end_ms')-array(rows,'start_ms')>=total-1e-6).all(),'outer clock')
    return dict(**idhead(s),images=n,**stages(rows),**setup(s),by50_pct=100*float(np.mean(total<=50)),by100_pct=100*float(np.mean(total<=100)))
def replay(s,rows,labels):
    done=[r for r in rows if r['status']=='1']
    drops=[r for r in rows if r['status']=='2']
    n=len(rows);c=len(done);hz=int(s['hz']);duration=int(s['duration'])
    require(c+len(drops)==n==hz*duration==int(s['count']) and c>0,'accounting')
    require([int(r['seq']) for r in rows]==list(range(n)),'arrival IDs')
    sched=array(rows,'scheduled_ms');arr=array(rows,'arrival_ms')
    require(np.all(np.abs(sched-np.arange(n)*1000/hz)<1e-6) and np.all(np.diff(arr)>=0),'arrival schedule')
    late=arr-sched
    require(np.min(late)>-1e-3,'early enqueue',np.min(late))
    starts=array(done,'start_ms');ends=array(done,'end_ms')
    service=ends-starts
    wait=starts-array(done,'arrival_ms')
    response=ends-array(done,'arrival_ms')
    require(np.all(wait>=0) and np.all(service>0) and np.all(service>=array(done,'total_ms')-1e-6),'causal order')
    require(np.all(starts[1:]>=ends[:-1]),'concurrent consumers')
    qin=array(rows,'queue_on_arrival')
    qstart=array(done,'queue_on_start')
    if s['policy']=='fifo':
        require(c==n,'FIFO drop')
        require(np.all(qin==np.arange(1,n+1)-np.searchsorted(starts,arr,side='right')),'FIFO incoming queue')
        require(np.all(qstart==np.searchsorted(arr,starts,side='right')-np.arange(1,n+1)),'FIFO outgoing queue')
    else:
        require(s['policy']=='latest' and np.all(qin==1) and np.all(qstart==0),'latest queue')
        for row in drops:
            i=int(row['seq'])
            require(i+1<n and float(row['drop_ms'])==arr[i+1] and float(row['drop_ms'])>=arr[i] and row['det_hash']=='0000000000000000' and float(row['start_ms'])==0,'replacement',i)
        for row in done:
            i=int(row['seq'])
            require(i+1==n or float(row['start_ms'])<=arr[i+1],'superseded service',i)
    timely50=int((response<=50).sum());timely100=int((response<=100).sum())
    window=int((ends<duration*1000).sum())
    a=dict(**idhead(s),arrivals=n,completed=c,replaced=n-c,window_completed=window,drained=c-window,by50=timely50,by100=timely100,
           window_ips=window/duration,drain_ms=max(0.,float(ends[-1])-duration*1000),
           completed_pct=100*c/n,replaced_pct=100*(n-c)/n,by50_pct=100*timely50/n,by100_pct=100*timely100/n,
           max_queue=int(qin.max()),mean_queue=avg(qin),late_max_ms=float(late.max()),response_max_ms=float(response.max()),
           **descr(late,'lateness'),**descr(wait,'wait'),**descr(service,'service'),**descr(response,'response'),**stages(done))
    if labels:
        def ng(r):return int(labels[r['image_id']]['gt'])
        def nt(r):return int(labels[r['image_id']]['tp25'])
        ann=sum(map(ng,rows))
        timely=[r for r,l in zip(done,response) if l<=100]
        agood=sum(map(nt,timely))
        delivered=sum(map(ng,done))
        anns100=sum(map(ng,timely))
        possible=sum(map(nt,rows))
        require(0<=agood<=possible<=ann and agood<=anns100<=delivered<=ann,'annotation denominator')
        a.update(annotations=ann,annotations_completed=delivered,annotations_by100=anns100,tp25_by100=agood,
                 annotations_replaced=ann-delivered,tp25_all_if_processed=possible,timely_annotation_pct=100*agood/ann)
    return a
def summarize(runs):
    grouped=groupby(runs,PK)
    rows=[]
    for keys,part in grouped.items():
        row=dict(zip(PK,keys));row['runs']=len(part)
        require(sorted(int(r['rep']) for r in part)==[1,2,3],'replicates',keys)
        require(all(list(p)==list(part[0]) for p in part),'columns')
        for k in part[0]:
            if k in PREFIX:continue
            v=[p[k] for p in part]
            row[k]=avg(v);row[k+'_sd']=sd(v)
        rows.append(row)
    return rows
def contrasts(results):
    out=[]
    def one(q,ref,what,metrics):
        require(len(q)==len(ref)==3,'pair length',what)
        q=sorted(q,key=lambda s:int(s['rep']));ref=sorted(ref,key=lambda s:int(s['rep']))
        for k in metrics:
            x=[a[k] for a in q];y=[b[k] for b in ref]
            d=[a-b for a,b in zip(x,y)]
            ratios=(100*(avg(x)/avg(y)-1)) if avg(y)!=0 and not k.endswith('_pct') else None
            out.append(dict(contrast=what,metric=k,unit='pp' if k.endswith('_pct') else ('images/s' if k.endswith('_ips') else 'ms'),
                         target_mean=avg(x),reference_mean=avg(y),delta=avg(d),delta_sd=sd(d),relative_pct=ratios,
                         target_runs='|'.join(a['id'] for a in q),reference_runs='|'.join(a['id'] for a in ref)))
    def filt(phase,m,mode,hz=0,policy='none',duration=0):
        return [s for s in results[phase] if (s['model'],s['mode'],int(s['hz']),s['policy'],int(s['duration']))==(m,mode,hz,policy,duration)]
    h='belt_M_H6';m='belt_M_MMSE';d='u8_nhwc';b='f16_bind_lut'
    for i in range(1,7):
        name='belt_M_H'+str(i)
        one(filt('input',name,b),filt('input',name,d),f'H{i}_bound_minus_default',['total_ms','input_ms','prepare_ms','input_api_ms','run_ms','post_ms','by50_pct','by100_pct'])
    one(filt('input',h,b),filt('input',m,d),'bound_H6_minus_M_MMSE',['total_ms','input_ms','run_ms','post_ms'])
    one(filt('micro',h,d),filt('micro',m,d),'H6_minus_M_MMSE_no_inference',['first_wall_ms','wall_ms','cpu_ms'])
    met=['response_p95_ms','response_p99_ms','service_ms','wait_ms','window_ips','drain_ms','completed_pct','by50_pct','by100_pct','timely_annotation_pct']
    for hz in [10,20,30]:
        for policy in ['fifo','latest']:
            one(filt('stream',h,b,hz,policy,12),filt('stream',h,d,hz,policy,12),f'H6_bound_minus_default_{hz}_{policy}',met)
        for model,mode in [(h,d),(h,b),(m,d),('belt_Y_MMSE',d)]:
            one(filt('stream',model,mode,hz,'latest',12),filt('stream',model,mode,hz,'fifo',12),f'latest_minus_fifo_{model}_{mode}_{hz}',met)
    return out
def run(output=ROOT/'results',partial=False):
    source=ROOT/'records/board'
    plans={s['id']:s for s in matrix()}
    programs=read(source/'runs.csv')
    require(len({r['id'] for r in programs})==len(programs) and (partial or set(plans)=={r['id'] for r in programs}),'matrix coverage')
    clocks=groupby(read(source/'telemetry.csv'),['id'])
    batches=read(source/'batches.csv')
    require(all(s['restored']=='1' and s['original_governors']==s['restored_governors'] for s in batches),'restoration')
    orders=groupby(read(source/'images.csv'),['dataset','split'])
    images={k:[s['image_id'] for s in v] for k,v in orders.items()}
    files={phase:groupby(read(source/(phase+'.csv.gz')),['id']) for phase in dict.fromkeys(r['phase'] for r in programs)}
    require(all(set(rows)=={(r['id'],) for r in programs if r['phase']==phase} for phase,rows in files.items()),'measurement ledger')
    traces={};labels={};measure=defaultdict(list);checks=[];temps=[]
    for s in programs:
        key=s['id'];p=s['phase'];mode=s['mode'];m=s['model'];split=s['split'];ds=project(m)
        require(all(s[k]==v for k,v in plans[key].items()) and s['exit']=='0' and s['checked']=='True','matrix identity',key)
        tele=clocks[key,]
        require(set(t['state'] for t in tele)=={'before','running','after'} and all(tuple(int(t[k]) for k in ['cpu_khz','npu_hz','dram_hz'])==(1800000,900000000,1056000000) for t in tele),'frequencies',key)
        soc=array(tele,'soc_mC')/1000
        temps.append(dict(**idhead(s),batch=s['batch'],samples=len(tele),min_C=min(soc),max_C=max(soc),start_C=soc[0],end_C=soc[-1]))
        rows=files[p][key,]
        require(len(rows)==int(s['count']),'samples',key)
        if p in ['call','micro']:
            require(int(s['warm'])==(20 if p=='call' else 0) and len(rows)==(200 if p=='call' else 101),'call plan')
            measure[p].append(call_measure(s,rows))
            continue
        order=images[ds,split]
        require(all(int(r['seq'])==i and r['image_id']==order[i%len(order)] for i,r in enumerate(rows)),'stimuli',key)
        require(int(s['warm'])==20 and (p=='stream' or len(rows)==len(order)),'plan',key)
        if p in ['predict','check']:
            labs=read(ROOT/'records/detection'/key/'images.csv')
            labels[key]={x['image_id']:x for x in labs}
            traces[key]={x['image_id']:x for x in rows}
            require(len(labels[key])==len(traces[key])==len(rows) and all(labels[key][x['image_id']]['text_sha256']==x['text_sha256'] and labels[key][x['image_id']]['pred']==x['detections'] for x in rows),'text identity',key)
        if p=='predict':continue
        baseline=ref_id(m,split,'u8_nhwc' if p=='check' else mode)
        ref=traces[baseline]
        completed=[x for x in rows if x.get('status','1')=='1']
        def diff(k):return sum(r[k]!=ref[r['image_id']][k] for r in completed)
        bad=diff('det_hash');bt=diff('text_sha256') if p!='stream' else 0
        require(bad==int(s['detection_hash_mismatches']) and bt==int(s['text_mismatches'] or 0),'mismatches')
        if p=='check':
            raw=diff('raw_sha256')
            n=sum(int(x['elements']) for x in rows)
            changed=sum(int(x['changed']) for x in rows)
            high=max(array(rows,'max_abs'));mae=float(array(rows,'sum_abs').sum())/n
            eq=(bad+bt+raw+changed)==0
            require(raw==int(s['raw_mismatches']) and n==int(s['elements'])==len(rows)*8400*69 and changed==int(s['changed']),'layout')
            require(almost(high,s['max_abs']) and almost(mae,s['mae']) and str(eq)==s['equivalent'],'numerical')
            checks.append(dict(**idhead(s),images=len(rows),raw_mismatches=raw,detection_hash_mismatches=bad,text_mismatches=bt,elements=n,changed=changed,max_abs=high,mae=mae,equivalent=int(eq)))
            continue
        require(bad+bt==0,'timed output',key)
        if p=='stream':
            row=replay(s,rows,labels[baseline])
            require(row['completed']==int(s['completed']) and row['replaced']==int(s['replaced']),'replay ledger',key)
        else:row=proc_measure(s,rows)
        measure[p].append(row)
    save(output/'temperatures.csv',temps)
    if checks:save(output/'equivalence.csv',checks)
    for p,rr in measure.items():
        save(output/(p+'_runs.csv'),rr)
        if not partial or all(len(q)==3 for q in groupby(rr,PK).values()):save(output/(p+'_summary.csv'),summarize(rr))
    if not partial:
        require(len(checks)==11 and {k:len(v) for k,v in measure.items()}==dict(call=48,micro=6,process=27,input=54,stream=78),'blocks')
    # The contrasts use only these three completed blocks. This also permits a partial
    # review while the other detector builds are pending. Full builds require the entire matrix above.
    if all(len(measure.get(k,[]))==n for k,n in [('micro',6),('input',54),('stream',78)]):
        require(sum(r['arrivals'] for r in measure['stream'])==28080,'arrival total')
        save(output/'timing_contrasts.csv',contrasts(measure))
    print('Board record checks',len(programs),'processes',len(checks),'equivalence comparisons',{p:len(rr) for p,rr in measure.items()})
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=ROOT/'results')
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    run(args.output,args.partial)
