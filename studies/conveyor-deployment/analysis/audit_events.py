"""Independent replay audit using event order, integer clocks and rational arithmetic.
No calls to the aggregation or plotting code. All inputs are published records.
"""
import csv,gzip,math
from statistics import mean,stdev
from collections import defaultdict,deque,Counter
from fractions import Fraction as F
from functools import lru_cache
MS=10**9  # integer units of 10^-9 ms, the clock precision used in the distributed CSV
SECOND=MS*1000
KEY=['model','mode','hz','duration','policy']
DIMS=['arrivals','started_in_window','completed','window_completed','replaced','drained','by50','by100',
      'timely_in_drain','annotations','annotations_completed','annotations_by100','annotations_replaced',
      'annotations_late','tp25_by100','tp25_late','tp25_replaced_reference','tp25_all_if_processed',
      'pred25_by100','unmatched25_by100','tp25_in_drain']
def valid(test,*msg):
    if not test:raise ValueError(msg)
def clock(x):
    head,tail=x.split('.')
    valid(len(tail)==9 and x[0]!='-',x)
    return int(head)*MS+int(tail)
def pct(a,n):return F(100*a,n)
def equal(actual,expected,*msg):
    if isinstance(expected,int):
        valid(str(expected)==actual,*msg,actual,expected)
    else:
        valid(math.isclose(float(actual),float(expected),abs_tol=1e-11,rel_tol=1e-12),*msg,actual,expected)
@lru_cache(None)
def read(name):
    f=gzip.open if name.suffix=='.gz' else open
    with f(name,'rt',encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
def keyed(name,keys):
    rows=read(name)
    a={tuple(x[k] for k in keys):x for x in rows}
    valid(len(a)==len(rows),name,'duplicate keys')
    return a
def cumulative(times,n):
    x=sorted(times)
    j,r=divmod((len(x)-1)*n,100)
    return F((100-r)*x[j]+r*x[min(j+1,len(x)-1)],100*MS)
def audit(out,logs,ref,events):
    key=out['id'];n=len(logs);duration=int(out['duration']);hz=int(out['hz']);limit=duration*SECOND
    valid(n==duration*hz and list(range(n))==[int(r['seq']) for r in logs],key,'size')
    pending=deque();newest=out['policy']=='latest'
    timeline=[];enq=[];start=[];finish=[];release=[];dropped=[]
    for i,r in enumerate(logs):
        a,s,e,d=[clock(r[k+'_ms']) for k in ['arrival','start','end','drop']]
        enq.append(a);start.append(s);finish.append(e);dropped.append(d)
        scheduled=clock(r['scheduled_ms'])
        valid(round(F(SECOND*i,hz))==scheduled,key,i,'scheduled tick rounding')
        release.append(a-scheduled)
        timeline.append((a,0,i))
        if s:timeline.append((s,1,i))
    busy=last=0;wait=[];response=[];service=[];gap=[];fail=set();seen=set()
    for t,event,i in sorted(timeline):
        if event==0:
            if newest and pending:
                old=pending.popleft()
                valid(t==dropped[old] and not start[old] and not finish[old],key,old,'replacement')
                fail.add(old)
            pending.append(i)
            valid(len(pending)==int(logs[i]['queue_on_arrival']),key,i,'enqueue size')
        else:
            valid(t>=last and pending and pending.popleft()==i,key,i,'order')
            valid(len(pending)==int(logs[i]['queue_on_start']),key,i,'service queue')
            if last:gap.append(t-max(enq[i],last))
            last=finish[i];seen.add(i)
            valid(t<last and t>=enq[i],key,i,'time')
            busy+=max(0,min(limit,last)-t)
            wait.append(t-enq[i]);response.append(last-enq[i]);service.append(last-t)
    valid(not pending and seen|fail==set(range(n)) and not seen&fail,key,'serial replay')
    sums=Counter()
    for i,r in enumerate(logs):
        im=ref[r['image_id'],];g=int(im['gt']);m=int(im['tp25']);b=int(im['pred25'])
        yes=i in seen;ok=yes and finish[i]<=enq[i]+100*MS
        late=yes and not ok;win=yes and finish[i]<limit
        valid(int(r['status'])==(1 if yes else 2),key,i,'outcome')
        a=dict(arrivals=1,started_in_window=yes and start[i]<limit,completed=yes,window_completed=win,
            replaced=not yes,drained=yes and not win,by50=yes and finish[i]<=enq[i]+50*MS,by100=ok,
            timely_in_drain=ok and not win,annotations=g,annotations_completed=g*yes,annotations_by100=g*ok,
            annotations_replaced=g*(not yes),annotations_late=g*late,tp25_by100=m*ok,tp25_late=m*late,
            tp25_replaced_reference=m*(not yes),tp25_all_if_processed=m,pred25_by100=b*ok,
            unmatched25_by100=(b-m)*ok,tp25_in_drain=m*(ok and not win))
        sums.update(a)
        if events is not None:
            record=events[key,str(i)]
            valid(record['state']==('timely' if ok else 'late' if yes else 'replaced'),key,i,'trace')
            for k,y in [('timely_matches',m*ok),('annotations',g),('reference_matches',m),
                        ('unmatched_timely',(b-m)*ok),('timely_predictions',b*ok)]:
                equal(record[k],int(y),key,i,k)
    t=F(sum(service),len(service)*MS)
    load=t*F(hz,1000)
    s=dict(sums)
    s.update(service_ms=t,wait_ms=F(sum(wait),len(wait)*MS),response_p95_ms=cumulative(response,95),response_max_ms=F(max(response),MS),
         window_ips=F(sums['window_completed'],duration),drain_s=F(max(last-limit,0),SECOND),rho=load,capacity_pct=min(F(100),100/load),
         busy_pct=pct(busy,limit),end_wait_ms=F(wait[-1],MS),gap_mean_ms=F(sum(gap),len(gap)*MS),
         gap_max_ms=F(max(gap),MS),max_enqueue_delay_ms=max(release)/MS,
         timely_annotation_pct=pct(sums['tp25_by100'],sums['annotations']))
    for f,nm in [('started_pct','started_in_window'),('window_pct','window_completed'),('completed_pct','completed'),
                ('replaced_pct','replaced'),('by50_pct','by50'),('by100_pct','by100')]:
        s[f]=pct(sums[nm],n)
    valid(set(s)==set(out)-set(KEY+['id','rep']),key,'columns')
    for k,v in s.items():equal(out[k],v,key,k)
    return s
def run(base,results):
    trace=results/'event_trace.csv'
    board=base/'board'
    static=defaultdict(dict)
    for sample in read(base/'detection/images.csv.gz'):
        static[sample['id']][sample['image_id'],]=sample
    records=defaultdict(list)
    for r in read(board/'stream.csv.gz'):records[r['id']].append(r)
    outputs=keyed(results/'replay_runs.csv',['id']);conditions=keyed(results/'replay_conditions.csv',KEY)
    events=keyed(trace,['id','seq']) if trace else None
    valid(set(records)=={id_ for id_, in outputs},'all runs')
    groups=defaultdict(list);vals=0;counts=Counter()
    for name,logs in records.items():
        out=outputs[name,]
        prefix='predict' if out['mode']=='u8_nhwc' else 'check'
        ref=static[prefix+'_'+out['model']+'_test_'+out['mode']+'_r1']
        s=audit(out,logs,ref,events)
        groups[tuple(out[k] for k in KEY)].append(s)
        vals+=len(s);counts.update({k:s[k] for k in DIMS})
    valid(set(groups)==set(conditions),'all conditions')
    if events is not None:valid(len(events)==counts['arrivals'],'trace length')
    for key,a in groups.items():
        target=conditions[key]
        valid(len(a)==int(target['runs'])==3,'run count',key)
        expected={}
        for k in a[0]:
            seq=[x[k] for x in a]
            if k in DIMS:expected[k]=sum(seq)
            else:
                expected[k]=mean(seq)
                expected[k+'_sd']=stdev(seq)
        expected.update(capacity_from_mean_pct=min(F(100),100/expected['rho']),
              max_gap_any_ms=max(x['gap_max_ms'] for x in a),max_response_any_ms=max(x['response_max_ms'] for x in a))
        valid(set(expected)==set(target)-set(KEY+['runs']),key,'summary fields')
        for k,x in expected.items():equal(target[k],x,key,k)
        vals+=len(expected)
    return dict(runs=len(outputs),conditions=len(groups),counts=counts,derived_fields=vals,
        events_in_timeline=counts['arrivals']+counts['completed'],trace_checked=events is not None)
