"""Independent public-table verifier with no imports from the main analysis implementation."""
from pathlib import Path
import csv,json,math,statistics,gzip,hashlib,sys,argparse
from collections import defaultdict,Counter
root=Path(__file__).resolve().parents[1]
obs=root/'records/board'
stat=statistics.fmean
def ensure(x,*desc):
    if not x:raise AssertionError(desc)
def get(path):
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def grouped(rows,*keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in keys)].append(r)
    return dict(out)
def index(rows,*keys):
    parts=grouped(rows,*keys);ensure(len(parts)==len(rows),'unique key',keys)
    return {k:v[0] for k,v in parts.items()}
def quantile(values,p):
    data=sorted(values);v=(len(data)-1)*p/100
    lo=math.floor(v);hi=math.ceil(v)
    if hi==lo:return data[lo]
    return (hi-v)*data[lo]+(v-lo)*data[hi]
class Audit:
    def __init__(self,directory):self.path=directory;self.count=0;self.maxdiff=0.
    def table(self,name):return get(self.path/(name+'.csv'))
    def eq(self,x,y,*details):
        self.count+=1
        if x in (None,''):
            ensure(y in (None,''),'missing cell',x,y,details);return
        ensure(y not in (None,''),'unexpected missing cell',details)
        d=abs(float(x)-float(y))
        self.maxdiff=max(self.maxdiff,d)
        ensure(math.isclose(float(x),float(y),abs_tol=2e-9,rel_tol=5e-11),x,y,d,details)
    def fields(self,r,ref):
        for name,x in ref.items():self.eq(x,r[name],r.get('id',r.get('model')),name)
    def dist(self,summary,key,values):
        self.eq(stat(values),summary[key+'_ms'],summary['id'],key)
        for p in (50,95,99):
            self.eq(quantile(values,p),summary[key+'_p'+str(p)+'_ms'],summary['id'],p,key)
    def ledger(self,key):
        return get(obs/(key+'.csv.gz'))
    def timings(self):
        master=index(get(obs/'runs.csv'),'id')
        ensure(len(master)==244,'runs')
        allruns={};counts=Counter()
        for kind in ('micro','call','process','input','stream'):
            raw=grouped(self.ledger(kind),'id')
            rr=self.table(kind+'_runs');agg=self.table(kind+'_summary')
            ensure(set(raw)=={(u['id'],) for u in rr},kind,'membership')
            for r in rr:
                key=r['id'];src=raw[key,];record=master[key,]
                ensure(len(src)==int(record['count']) and record['phase']==kind,'count',key)
                allruns[key]=r;counts[kind]+=len(src)
                for k in ('mode','model','split','hz','duration','policy','rep'):ensure(r[k]==record[k],key,k)
                if kind!='stream':
                    for k in ('setup_ms','init_ms','allocation_ms','binding_ms','preload_ms'):self.eq(record[k],r[k],key,k)
                if kind=='micro':
                    self.eq(100,r['stable_n'])
                    for name,label in [('wall_ms','wall'),('thread_cpu_ms','cpu')]:
                        self.eq(src[0][name],r['first_'+label+'_ms'])
                        self.dist(r,label,[float(t[name]) for t in src[1:]])
                    self.eq(100*float(r['cpu_ms'])/float(r['wall_ms']),r['cpu_over_wall_pct'])
                elif kind=='call':
                    self.eq(200,r['calls'])
                    self.dist(r,'call',[float(t['wall_ms']) for t in src])
                else:
                    completed=[t for t in src if t.get('status','1')=='1']
                    stagekeys=['preprocess_ms','prepare_ms','input_api_ms','run_ms','get_ms','post_ms','cleanup_ms']
                    estimates={name:stat(float(t[name]) for t in completed) for name in stagekeys+['input_cpu_ms','prepare_cpu_ms']}
                    total=[float(t['total_ms']) for t in completed]
                    for x,t in zip(total,completed):self.eq(x,math.fsum(float(t[name]) for name in stagekeys),key,t['seq'])
                    self.dist(r,'total',total)
                    estimates.update(input_ms=estimates['prepare_ms']+estimates['input_api_ms'],
                                     other_ms=stat(total)-estimates['run_ms'],run_share_pct=100*estimates['run_ms']/stat(total))
                    self.fields(r,estimates)
                    if kind=='stream':self.stream_row(r,src)
                    else:
                        self.eq(len(completed),r['images'])
                        for d in (50,100):self.eq(100*sum(t<=d for t in total)/len(total),r[f'by{d}_pct'])
            keys=['phase','model','mode','split','hz','duration','policy']
            sets=grouped(rr,*keys)
            ensure(len(sets)==len(agg),'conditions',kind)
            for r in agg:
                section=sets[tuple(r[k] for k in keys)]
                self.eq(len(section),r['runs'])
                ensure(len(section)==3 and {n['rep'] for n in section}=={'1','2','3'},'repeats',r)
                for col in section[0]:
                    if col in keys+['id','rep']:continue
                    members=[float(m[col]) for m in section]
                    self.eq(stat(members),r[col],'run mean',kind,col)
                    self.eq(statistics.stdev(members),r[col+'_sd'],'sample SD',kind,col)
        ensure(counts==dict(stream=28080,input=54*222,process=27*222,micro=606,call=9600),'measurement counts',counts)
        for x in self.table('timing_contrasts'):
            a,b=([float(allruns[key][x['metric']]) for key in x[n].split('|')] for n in ('target_runs','reference_runs'))
            self.eq(stat(a),x['target_mean']);self.eq(stat(b),x['reference_mean'])
            self.eq(stat(a)-stat(b),x['delta'])
            self.eq(statistics.stdev(u-v for u,v in zip(a,b)),x['delta_sd'])
            if x['unit']=='pp' or not stat(b):self.eq(None,x['relative_pct'])
            else:self.eq((stat(a)-stat(b))*100/stat(b),x['relative_pct'])
        print('Ledger totals',dict(counts))
    def stream_row(self,r,src):
        w=int(r['duration']);hz=int(r['hz']);n=w*hz
        mode=r['mode']
        base=('predict' if mode=='u8_nhwc' else 'check')+'_'+r['model']+'_test_'+mode+'_r1'
        label={t['image_id']:t for t in get(root/'records/detection'/base/'images.csv')}
        order=[a['image_id'] for a in get(obs/'images.csv') if a['dataset']=='belt' and a['split']=='test']
        arr=[];late=[];dur=[];wait=[];response=[];q=[];windows=dropped=gt=delivered=ontime=tp=upper=0
        events=[]
        for j,z in enumerate(src):
            i=z['image_id']
            ensure(j==int(z['seq']) and i==order[j%len(order)],'stream order')
            actual=float(z['arrival_ms']);end=float(z['end_ms']);start=float(z['start_ms'])
            g=int(label[i]['gt']);correct=int(label[i]['tp25'])
            gt+=g;upper+=correct;q.append(int(z['queue_on_arrival']));arr.append(actual)
            self.eq(1000*j/hz,z['scheduled_ms'])
            late.append(actual-float(z['scheduled_ms']))
            events.append((actual,0,j))
            if z['status']=='2':
                dropped+=1
                ensure(j+1<n and z['drop_ms']==src[j+1]['arrival_ms'] and r['policy']=='latest','replacement',j)
            else:
                events.append((start,1,j))
                ensure(z['status']=='1' and actual<=start<end,'time order',j)
                response.append(end-actual);wait.append(start-actual);dur.append(end-start)
                delivered+=g;windows+=int(end<1000*w)
                if end-actual<=100:ontime+=g;tp+=correct
        # Independent event replay of the queue, including the drain.
        import collections
        queue=collections.deque()
        for stamp,event,j in sorted(events):
            if event:
                ensure(queue.popleft()==j and len(queue)==int(src[j]['queue_on_start']),'dequeue',j)
            else:
                if r['policy']=='latest' and queue:
                    old=queue.pop()
                    ensure(src[old]['status']=='2' and float(src[old]['drop_ms'])==stamp,'superseded frame')
                queue.append(j)
                ensure(len(queue)==q[j],'depth',j)
        ensure(not queue and len(response)+dropped==n,'empty drain')
        self.fields(r,dict(arrivals=n,completed=n-dropped,replaced=dropped,window_completed=windows,drained=n-dropped-windows,
                        completed_pct=100-100*dropped/n,replaced_pct=100*dropped/n,mean_queue=stat(q),max_queue=max(q),
                        window_ips=windows/w,drain_ms=max(0,max(float(z['end_ms']) for z in src)-1000*w),
                        response_max_ms=max(response),late_max_ms=max(late),annotations=gt,annotations_completed=delivered,
                        annotations_replaced=gt-delivered,annotations_by100=ontime,tp25_by100=tp,tp25_all_if_processed=upper,timely_annotation_pct=tp/gt*100))
        for key,data in [('response',response),('service',dur),('wait',wait),('lateness',late)]:self.dist(r,key,data)
        for deadline in (50,100):
            k=sum(v<=deadline for v in response)
            self.eq(k,r['by'+str(deadline)]);self.eq(k/n*100,r['by'+str(deadline)+'_pct'])
    def accuracy(self):
        for prefix in ('','group_'):
            raw=self.table(prefix+'per_class');macro=self.table(prefix+'accuracy')
            parts=grouped(raw,'id','scope')
            lookup={}
            for u in raw:lookup[u['id'],u['scope'],u['name']]=u
            ensure(len(lookup)==len(raw) and len(parts)==len(macro),'scopes')
            for u in macro:
                key=(u['id'],u['scope']);t=parts[key]
                lookup[(*key,'macro')]=u
                rows=[z for z in t if int(z['gt'])]
                self.eq(len(rows),u['supported'])
                ensure('|'.join(z['name'] for z in rows)==u['class_set'],'support')
                for k in ('gt','pred'):self.eq(sum(int(z[k]) for z in t),u[k])
                for k in ('P','R','AP50','AP5095','coco_AP50','coco_AP5095'):
                    if k not in u:continue
                    for z in t:
                        if int(z['gt'])==0:self.eq(None,z[k])
                        elif int(z['pred'])==0:self.eq(0,z[k])
                    if prefix and len(rows)!=len(t):self.eq(None,u[k])
                    else:self.eq(stat(float(z[k]) for z in rows),u[k])
                for k in ('AP50','AP5095'):
                    name='foreign_block_'+k
                    if name in u:
                        both=[float(z[k]) for z in rows if z['name'] in ('foreign','block')]
                        self.eq(stat(both) if len(both)==2 and u['dataset']=='belt' and u['split']=='test' else None,u[name])
            for u in self.table(prefix+'paired'):
                a,b=[lookup[u[k],u['scope'],u['name']] for k in ('id','reference_id')]
                ensure(a['gt']==b['gt']==u['gt'] and a['model'].split('_')[:2]==b['model'].split('_')[:2],'paired base')
                for col in u:
                    if col.endswith('_pp'):
                        k=col[:-3]
                        self.eq((float(a[k])-float(b[k]))*100 if a.get(k) else None,u[col])
    def nodes(self):
        for u in self.table('nodes'):
            if not hasattr(self,'by_node'):self.by_node={}
            m=u['model']
            if m not in self.by_node:self.by_node[m]=grouped(get(root/'records/nodes'/(m+'.csv.gz')),'order','node')
            rows=self.by_node[m][u['order'],u['node']]
            ensure(len(rows)==35,'node sample')
            for k in ['cumulative_cos','local_cos','cumulative_l2','local_l2']:
                vals=[]
                for r in rows:
                    try:y=float(r[k])
                    except ValueError:continue
                    if math.isfinite(y):vals.append(y)
                self.eq(len(vals),u[k+'_n']);self.eq(35-len(vals),u[k+'_missing'])
                if vals:
                    self.eq(stat(vals),u[k+'_mean']);self.eq(statistics.median(vals),u[k+'_median'])
                    self.eq(min(vals),u[k+'_minimum']);self.eq(max(vals),u[k+'_maximum'])
                    self.eq(statistics.stdev(vals) if len(vals)>1 else None,u[k+'_sd'])
    def score_checks(self):
        probes=get(obs/'layout_probe.csv')
        for result in self.table('layout_probe'):
            if result['case']=='formal_test':
                run,=[r for r in get(obs/'runs.csv') if r['mode']=='u8_nchw']
                tests=[r for r in get(obs/'check.csv.gz') if r['id']==run['id']]
                self.fields(result,dict(images=len(tests),unique_hashes=len(set(x['raw_sha256'] for x in tests)),
                    detections=sum(int(t['detections']) for t in tests),same_as_reference=len(tests)-int(run['raw_mismatches']),
                    warm=run['warm'],normalization_errors=run['normalization_errors'],layout_errors=run['layout_errors']))
                continue
            positions=[p for p,u in enumerate(probes) if u['case']==result['case']]
            self.fields(result,dict(images=len(positions),detections=sum(int(probes[i]['detections']) for i in positions),
                same_as_reference=sum(probes[i]['output_sha256']==probes[i//7*7]['output_sha256'] for i in positions),
                same_as_previous=None if not positions[0] else sum(probes[i]['output_sha256']==probes[i-1]['output_sha256'] for i in positions)))
        for summary in self.table('retained_scores'):
            rows=get(root/'records/detection'/summary['id']/'images.csv')
            freq=Counter()
            for t in rows:
                if t['lowest']:freq[float(t['lowest'])]+=int(t['at_lowest'])
            pred=Counter(int(r['pred']) for r in rows)
            low=min(freq,default=None)
            values=dict(images=sum(pred.values()),empty_images=pred[0],cap_images=pred[128],minimum=low,at_minimum=freq[low])
            for field in ('pred','pred25','tp25'):values[field]=sum(map(int,(r[field] for r in rows)))
            self.fields(summary,values)
        probes=grouped(get(obs/'score_probes.csv'),'model')
        for m in self.table('score_probes'):
            data=probes[m['model'],]
            low=Counter()
            for r in data:low[float(r['minimum'])]+=int(r['at_minimum'])
            values=dict(images=len(set(t['image_sha256'] for t in data)),maps=len(data),cells=8400*8,
                        classes=int(data[0]['classes']),minimum=min(low),at_minimum=low[min(low)],
                        largest_abs_diff=max(map(float,(t['largest_abs_diff'] for t in data))))
            for field in ('values','changed','accepted_cells','highest_tied','all_equal_cells'):
                values[field]=sum(int(t[field]) for t in data)
            self.fields(m,values)
    def order_checks(self):
        rows=self.table('tie_order')
        regular=index(self.table('accuracy'),'id')
        cl=index(self.table('per_class'),'id','name')
        hist=index(rows,'id','name')
        ensure(len(hist)==len(regular)+len(cl),'orders')
        for k,r in hist.items():
            key,label=k
            original=regular[key,] if label=='macro' else cl[k]
            for name in ('images','gt','pred','AP50','AP5095'):self.eq(original[name],r[name],k,name)
            if label!='macro':self.eq(int(original['pred'])-int(original['ties']),r['unique_scores'])
            for name in ('AP50','AP5095'):
                self.eq(100*(float(r['reverse_'+name])-float(r[name])) if r[name] else None,r['order_'+name+'_pp'])
        for (key,),parts in grouped(rows,'id').items():
            out=hist[key,'macro']
            for k in ('gt','pred','unique_scores','shared_values','shared_detections'):
                self.eq(sum(int(s[k]) for s in parts if s['name']!='macro'),out[k])
            for name in ('AP50','AP5095'):
                self.eq(stat(float(s['reverse_'+name]) for s in parts if s['name']!='macro' and int(s['gt'])),out['reverse_'+name])
        pairs=index([r for r in self.table('paired') if r['name']=='macro'],'id','reference_id')
        checks=self.table('tie_paired')
        ensure(len(checks)==len(pairs),'paired order checks')
        for r in checks:
            a,b=r['id'],r['reference_id']
            for name in ('AP50','AP5095'):
                key=name+'_pp'
                self.eq(r[key],pairs[a,b][key])
                diff=(float(hist[a,'macro']['reverse_'+name])-float(hist[b,'macro']['reverse_'+name]))*100
                self.eq(diff,r['reverse_'+key])
                self.eq(diff-float(r[key]),r['order_'+key])
    def recall_checks(self):
        rows=self.table('recall_support')
        found=index(rows,'id','name')
        classes=self.table('per_class')
        scores=self.table('accuracy')
        ensure(len(rows)==len(classes)+len(scores),'recall rows')
        reference=index(classes+[{**x,'name':'macro'} for x in scores],'id','name')
        ensure(set(reference)==set(found),'recall set')
        # For G annotations, T matches and N predicted boxes, the segment to
        # (1, 0) is linear with initial precision T/N. The sum on its strict
        # interior is a triangular number. Work in integers until division.
        def tail(t,n,g):
            if not g:return None
            if not t or t==g:return 0.
            count=99-100*t//g
            return t*g*count*(count+1)/(20000*n*(g-t))
        for total in scores:
            key=total['id']
            rankrows=[x for x in get(root/'records/detection'/key/'ranks.csv') if x['scope']=='all']
            for x in rankrows:
                n,g=int(x['pred']),int(x['gt'])
                hits=[len(n0.split()) for n0 in x['tp_ranks'].split(';')]
                ensure(len(hits)==10 and min(hits)>=0 and max(hits)<=min(n,g),'counts')
                out=found[key,x['name']]
                self.fields(out,dict(matches50=hits[0],recall50=hits[0]/g if g else None,
                            tail_AP50=tail(hits[0],n,g),tail_AP5095=stat(tail(k,n,g) for k in hits) if g else None))
            summary=found[key,'macro']
            valid=[found[key,x['name']] for x in rankrows if int(x['gt'])]
            self.eq(summary['matches50'],sum(int(x['matches50']) for x in valid))
            for k in ('recall50','tail_AP50','tail_AP5095'):
                self.eq(summary[k],stat(float(x[k]) for x in valid))
        for k,v in found.items():
            self.fields(v,{c:reference[k][c] for c in ['gt','pred','AP50','AP5095','coco_AP50','coco_AP5095']})
    def coordinates(self):
        observed=index(self.table('coordinate_check'),'id','name')
        source=index(self.table('recall_support'),'id','name')
        events=index(get(root/'records/detection/overlap_events.csv'),'id','name')
        ensure(set(source)==set(observed),'coordinate scope')
        ensure(set(events)=={k for k in source if k[1]!='macro'},'rank coverage')
        fields=['AP50','AP5095','coco_AP50','coco_AP5095']
        for k,t in observed.items():
            self.fields(t,{n:source[k][n] for n in ['gt',*fields]})
            for a in ['id','dataset','model','mode','split','source','name']:ensure(t[a]==source[k][a],'identity',k,a)
            for field in fields:
                new=t['decimal_'+field]
                self.eq(100*float(new)-100*float(t[field]) if int(t['gt']) else None,t['change_'+field+'_pp'],k,field)
                if not int(t['gt']):self.eq(None,new)
            if k in events:
                e=events[k]
                ensure(e['largest_distance']==t['largest_distance'] and 0<=float(t['largest_distance'])<1e-12,'boundary',k)
                for prefix,score in [('coco','coco_'),('study','')]:
                    items=[x for action in ['gain','loss'] for x in e[prefix+'_'+action].split()]
                    self.eq(len(items),t[prefix+'_events'],k)
                    if not items:self.eq(t[score+'AP5095'],t['decimal_'+score+'AP5095'],k)
                    if not any(x.startswith('50:') for x in items):self.eq(t[score+'AP50'],t['decimal_'+score+'AP50'],k)
            else:
                part=[row for (i,j),row in observed.items() if i==k[0] and j!='macro']
                for key in ['coco_events','study_events']:self.eq(sum(int(a[key]) for a in part),t[key],k)
                for field in fields:
                    m='decimal_'+field
                    self.eq(stat(float(a[m]) for a in part if int(a['gt'])),t[m],k)
                ensure(max(float(a['largest_distance']) for a in part)==float(t['largest_distance']),'max distance')
    def partitions(self):
        stats=index(self.table('partition_checks'),'dataset')
        ensure(set(stats)=={('belt',),('neu',)},'dataset register')
        for tag in ('belt','neu'):
            folder=root/'data'/tag
            result=stats[tag,]
            prior=json.loads((folder/'audit.json').read_text(encoding='utf8'))
            source=get(folder/'manifest.csv')
            byname={r['image']:r for r in source};ensure(len(source)==len(byname),'manifest')
            n={key:len({row[key] for row in source}) for key in ('pixels','sha256')}
            # No identity occurs more than twice. Excess entries then equal pairs.
            for key in n:ensure(max(Counter(r[key] for r in source).values())<=2,'multiplicity')
            a=get(folder/'calibration.csv')
            cal=[byname[r['image']] for r in a]
            ensure(len({r['pixels'] for r in cal})==500 and {r['split'] for r in cal}=={'train'},'calibration set')
            # Independently count candidates by split and count distinct test images.
            hashes={s:[int(r['phash'],16) for r in source if r['split']==s] for s in ['train','val','test']}
            for u,v in [('train','val'),('train','test'),('val','test')]:
                per_image=[sum(bin(h^g).count('1')<=6 for g in hashes[u]) for h in hashes[v]]
                self.eq(sum(per_image),result['near_'+u+'_'+v],tag,u,v)
                if (u,v)==('train','test'):
                    self.eq(sum(i!=0 for i in per_image),result['test_near_train'],tag,'distinct test images')
            sp=prior['splits']
            for s,rec in sp.items():
                for key in ('images','boxes','duplicate_boxes'):self.eq(result[s+'_'+key],rec[key],tag,s,key)
            x=sum(int(r['boxes'])-int(r['duplicates']) for r in source if r['split']=='train')
            verified=None
            if tag=='neu':
                report=json.loads((folder/'xml_check.json').read_text(encoding='utf8'))
                verified=report['box_match']
                self.eq(report['xml_boxes'],result['boxes'])
                self.eq(report['yolo_boxes'],result['boxes'])
                ensure(verified==report['jpeg_match']==report['pixel_match'] and not report['missing'],'reference archive')
            self.fields(result,dict(images=len(source),boxes=sum(int(t['boxes']) for t in source),
                empty=sum(t['boxes']=='0' for t in source),duplicate_boxes=sum(int(t['duplicates']) for t in source),
                duplicate_byte_pairs=len(source)-n['sha256'],duplicate_pixel_pairs=len(source)-n['pixels'],
                loaded_train_boxes=x,calibration=len(cal),calibration_boxes=sum(int(t['boxes']) for t in cal),
                cross_split_identical=prior['cross_split_identical'],near_pairs=prior['near_pairs'],
                cross_split_near_pairs=prior['cross_split_hits'],verified_xml_images=verified))
    def audit(self):
        self.partitions();self.timings();self.accuracy();self.nodes();self.score_checks();self.order_checks();self.recall_checks();self.coordinates()
        return dict(verified=True,cells_checked=self.count,max_absolute_error=self.maxdiff)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tables',type=Path,default=root/'results')
    parser.add_argument('--receipt',type=Path)
    args=parser.parse_args()
    report=Audit(args.tables).audit()
    print(json.dumps(report))
    if args.receipt:args.receipt.write_text(json.dumps(report,indent=2)+'\n')
