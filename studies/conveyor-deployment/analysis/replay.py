"""Offline deadline and queue accounting for the two protocols.

Uses timestamps, run plans, per-image annotation and detection counts and the
separately saved reference fingerprints. Does not run a detector. Missing
responses of replaced frames remain missing, including in the exported trace.
"""
from collections import defaultdict, Counter
from decimal import Decimal
from statistics import mean,stdev
from math import isclose
import csv,gzip

IDENTITY=['model','mode','hz','duration','policy']
COUNTS='arrivals started_in_window completed window_completed replaced drained by50 by100 timely_in_drain annotations annotations_completed annotations_by100 annotations_replaced annotations_late tp25_by100 tp25_late tp25_replaced_reference tp25_all_if_processed pred25_by100 unmatched25_by100 tp25_in_drain'.split()
CONDITION='service_ms wait_ms response_p95_ms response_max_ms window_ips drain_s rho capacity_pct started_pct window_pct completed_pct replaced_pct by50_pct by100_pct timely_annotation_pct busy_pct end_wait_ms gap_mean_ms gap_max_ms max_enqueue_delay_ms'.split()

def check(value,*msg):
    if not value:raise ValueError(msg)
def read(path):
    op=gzip.open if path.suffix=='.gz' else open
    with op(path,'rt',newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def write(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def keyed(rows,k):
    t={x[k]:x for x in rows}
    check(len(t)==len(rows),'duplicate key',k)
    return t
def group(rows,keys):
    out=defaultdict(list)
    for x in rows:out[tuple(x[k] for k in keys)].append(x)
    return out
def quantile(xs,num=95):
    s=sorted(xs)
    i,r=divmod((len(xs)-1)*num,100)
    return s[i] if r==0 else (s[i]*(100-r)+s[i+1]*r)/100

def assemble(base,ref_tables):
    board=base/'board'
    plan=keyed([x for x in read(base/'matrix.csv') if x['phase']=='stream'],'id')
    ledger=keyed(read(ref_tables/'stream_runs.csv'),'id')
    byrun=group(read(board/'stream.csv.gz'),['id'])
    refgroups=group(read(board/'check.csv.gz')+read(board/'predict.csv.gz'),['id'])
    check(set(plan)==set(ledger)=={k for k, in byrun},'run inventory')
    order=[x for x in read(base/'partition.csv') if x['split']=='test']
    static=group(read(base/'detection/images.csv.gz'),['id'])
    test=[x['image_id'] for x in sorted(order,key=lambda x:int(x['order']))]
    runs=[]; trace=[]; sequence={}
    for key,p in plan.items():
        row=ledger[key]; logs=byrun[key,]
        check(all(p[k]==row[k] for k in IDENTITY+['rep']),key,'identity')
        n,hz,T=map(int,(p['count'],p['hz'],p['duration']))
        check(n==len(logs)==hz*T,key,'arrival count')
        ref=('predict' if p['mode']=='u8_nhwc' else 'check')+'_'+p['model']+'_test_'+p['mode']+'_r1'
        labels=keyed(static[ref,],'image_id')
        hashes=keyed(refgroups[ref,],'image_id')
        check(set(labels)==set(hashes),ref,'image sets')
        ordered=[x['image_id'] for x in logs]
        check(set(test)==set(labels) and ordered==[test[i%len(test)] for i in range(n)],key,'board order')
        check(ordered==sequence.setdefault(n,ordered),key,'sequence')
        check(ordered==[ordered[j%len(labels)] for j in range(n)],key,'cycle')
        check(len(set(ordered))==min(len(labels),n),key,'initial pass')
        counts=Counter(); response=[]; waits=[]; services=[]; gaps=[]; delays=[]
        end_prev=Decimal(0); busy_time=Decimal(0); last_a=None
        for i,x in enumerate(logs):
            img=x['image_id']; truth=labels[img]; f=hashes[img]
            check(x['seq']==str(i) and x['status'] in ('1','2'),key,i,'status or index')
            check(f['text_sha256']==truth['text_sha256'],ref,img,'prediction identity')
            g,m,b=map(int,(truth['gt'],truth['tp25'],truth['pred25']))
            check(0<=m<=min(g,b),ref,img,'match limit')
            a,s,e,d,sch=(Decimal(x[k+'_ms']) for k in ['arrival','start','end','drop','scheduled'])
            check(abs(sch-Decimal(1000*i)/hz)<=Decimal('0.000001'),key,i,'planned time')
            check(a>=sch and (last_a is None or a>=last_a),key,i,'enqueue')
            delays.append(a-sch)
            counts.update(dict(arrivals=1,annotations=g,tp25_all_if_processed=m))
            completed=x['status']=='1'
            if completed:
                check(s>=a and s>=end_prev and e>s and d==0,key,i,'serial service')
                check(x['det_hash']==f['det_hash'] and int(x['detections'])==int(truth['pred']),key,i,'prediction identity')
                if p['policy']=='latest' and i+1<n:check(s<=Decimal(logs[i+1]['arrival_ms']),key,i,'old pending frame')
                R=e-a; W=s-a; S=e-s
                check(W+S==R and S>=Decimal(x['total_ms'])-Decimal('0.000001'),key,i,'clock')
                if p['policy']=='fifo' and i:
                    # The measured gap includes scheduling/dispatcher delays beyond the ideal recurrence.
                    gap=W-max(Decimal(0),waits[-1]+services[-1]-(a-last_a))
                    check(gap==s-max(a,end_prev) and gap>=0,key,i,'FIFO recurrence')
                    gaps.append(gap)
                elif end_prev:
                    gaps.append(s-max(a,end_prev))
                services.append(S); waits.append(W); response.append(R)
                busy_time+=max(Decimal(0),min(Decimal(T*1000),e)-s)
                end_prev=e
                timely=R<=100; within=e<T*1000
                counts.update(dict(completed=1,started_in_window=int(s<T*1000),window_completed=int(within),
                      drained=int(not within),by50=int(R<=50),by100=int(timely),
                      timely_in_drain=int(timely and not within),annotations_completed=g,
                      annotations_by100=g*timely,annotations_late=g*(not timely),
                      tp25_by100=m*timely,tp25_late=m*(not timely),pred25_by100=b*timely,
                      unmatched25_by100=(b-m)*timely,tp25_in_drain=m*(timely and not within)))
            else:
                check(p['policy']=='latest' and s==0 and e==0 and d>=a and i+1<n and
                      d==Decimal(logs[i+1]['arrival_ms']),key,i,'invalid replacement')
                counts.update(dict(replaced=1,annotations_replaced=g,tp25_replaced_reference=m))
                R=W=S='';timely=within=False
            last_a=a
            trace.append(dict(id=key,seq=i,image_id=img,scheduled_ms=sch,arrival_ms=a,
                start_ms=s if completed else '',end_ms=e if completed else '',replacement_ms='' if completed else d,
                state='replaced' if not completed else ('timely' if timely else 'late'),
                wait_ms=W,service_ms=S,response_ms=R,in_window=int(within),
                annotations=g,reference_matches=m,timely_matches=m*timely,timely_predictions=b*timely,unmatched_timely=(b-m)*timely))
        c={k:counts[k] for k in COUNTS}
        check(c['completed']+c['replaced']==n and c['completed']==c['drained']+c['window_completed'],key,'balance')
        check(c['annotations']==sum(c[k] for k in ('annotations_by100','annotations_replaced','annotations_late')),key,'box balance')
        check(c['tp25_all_if_processed']==sum(c[k] for k in ('tp25_by100','tp25_late','tp25_replaced_reference')),key,'match balance')
        check(c['by50']<=c['by100']<=c['completed'] and c['window_completed']<=c['started_in_window']<=c['completed'],key,'order')
        check(c['tp25_by100']<=c['annotations_by100'] and c['tp25_by100']<=c['pred25_by100'],key,'numerator')
        check(c['pred25_by100']==c['tp25_by100']+c['unmatched25_by100'],key,'prediction balance')
        Sbar=mean(services); load=hz*Sbar/1000
        measures=dict(service_ms=float(Sbar),wait_ms=float(mean(waits)),response_p95_ms=float(quantile(response)),
            response_max_ms=float(max(response)),window_ips=c['window_completed']/T,
            drain_s=float(max(Decimal(0),end_prev-T*1000)/1000),
            rho=float(load),capacity_pct=float(min(100,100/load)),
            started_pct=100*c['started_in_window']/n,window_pct=100*c['window_completed']/n,
            completed_pct=100*c['completed']/n,replaced_pct=100*c['replaced']/n,
            by50_pct=100*c['by50']/n,by100_pct=100*c['by100']/n,
            timely_annotation_pct=100*c['tp25_by100']/c['annotations'],
            busy_pct=float(busy_time/(T*10)),end_wait_ms=float(waits[-1]),
            gap_mean_ms=float(mean(gaps)),gap_max_ms=float(max(gaps)),max_enqueue_delay_ms=float(max(delays)))
        for k in set(c).intersection(row):check(int(row[k])==c[k],key,k)
        for k in set(measures).intersection(row):
            check(isclose(float(row[k]),measures[k],abs_tol=1e-11,rel_tol=1e-12),key,k,measures[k],row[k])
        check(isclose(measures['drain_s']*1000,float(row['drain_ms']),abs_tol=1e-11,rel_tol=1e-12),key,'drain')
        runs.append(dict(id=key,**{k:p[k] for k in IDENTITY+['rep']},**c,**measures))
    summaries=[]
    for desc,grouped in group(runs,IDENTITY).items():
        check(len(grouped)==3 and {int(x['rep']) for x in grouped}=={1,2,3},desc,'replicates')
        s=dict(zip(IDENTITY,desc));s['runs']=len(grouped)
        for k in COUNTS:s[k]=sum(z[k] for z in grouped)
        for k in CONDITION:
            vals=[z[k] for z in grouped]
            s[k]=mean(vals);s[k+'_sd']=stdev(vals)
        s['capacity_from_mean_pct']=min(100.,100./s['rho'])
        s['max_gap_any_ms']=max(z['gap_max_ms'] for z in grouped)
        s['max_response_any_ms']=max(z['response_max_ms'] for z in grouped)
        for k,d in [('by100','arrivals'),('tp25_by100','annotations')]:
            check(len(set(x[d] for x in grouped))==1,desc,'unequal denominators',d)
            metric='by100_pct' if d=='arrivals' else 'timely_annotation_pct'
            check(abs(s[metric]-100*s[k]/s[d])<1e-12,desc,metric)
        summaries.append(s)
    return runs,summaries,trace


def run(base,out):
    runs,conditions,events=assemble(base,out)
    for name,rows in [('replay_runs',runs),('replay_conditions',conditions),('event_trace',events)]:
        write(out/(name+'.csv'),rows)
