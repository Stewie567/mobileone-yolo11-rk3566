"""From stored decimal coordinates to per-class study and COCO hit positions.
Rebuild both binary64 matchers and test the effect of exact integer comparisons on the stored text.
The official COCO implementation supplies the reported comparison, not this diagnostic.
"""
from pathlib import Path
from decimal import Decimal as D
from collections import Counter,defaultdict
import csv,hashlib,json,argparse
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
U=10**24
def ok(test,*why):
    if not test:raise ValueError(why)
def load(p):return json.loads(p.read_bytes())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def scaled(s):
    x=D(s)
    ok(x.is_finite() and x.as_tuple().exponent>=-24,'coordinate')
    return int(x*U)
def parse(file,nc,det):
    by_class=defaultdict(list)
    for j,line in enumerate(file.read_text(encoding='utf-8-sig').splitlines()):
        if not line.strip():continue
        p=line.split()
        ok(len(p)==5+det,'columns')
        c=int(p[0]);score=scaled(p[1]) if det else U
        x,y,w,t=map(scaled,p[-4:])
        bx=(2*x-w,2*y-t,2*x+w,2*y+t,4*w*t)
        ok(0<=c<nc and 0<w and 0<t and U//1000<=score<=U and min(bx[:2])>=-U//500000 and max(bx[2:4])<=2*U+U//500000,'bounds',file.name)
        by_class[c].append((score,j,bx))
    for c in by_class:by_class[c].sort(key=lambda r:-r[0])
    return by_class
def overlaps(p,gt):
    x,y,z,t,s=p
    out=[]
    for j,(_,_,(l,u,r,b,a)) in enumerate(gt):
        inter=max(0,min(z,r)-max(x,l))*max(0,min(t,b)-max(y,u))
        denom=a+s-inter
        if inter*2>=denom:out.append((inter,denom,j))
    return out
def take(hits,used,reverse):
    # The study picks the first largest overlap. COCO keeps the last equal eligible overlap.
    value=0
    for k in range(10):
        num,den,idx=0,1,None
        for a,b,j in hits:
            if j in used[k] or a*20<b*(k+10):continue
            delta=den*a-num*b
            if delta>0 or (reverse and delta==0):num,den,idx=a,b,j
        if idx is not None:
            used[k].add(idx)
            value|=1<<k
    return value
def unpack(encoded):
    v=encoded.split(';')
    ok(len(v)==10,'ten thresholds')
    return [list(map(int,t.split())) for t in v]
def ranked(seq,alt,exact=False):
    out=[[] for _ in range(10)];n=0
    for s in seq:
        mask=s[(4 if exact else 6)+int(alt)]
        if mask<0:continue
        n+=1
        while mask:
            k=mask.bit_length()-1;mask-=(1<<k)
            out[k].append(n)
    return n,out
def first_max(rank,gt,pred):
    if gt==0:return None,None,None,0
    if not rank:return 0,0,1 if pred else None,0
    # F1 is 2TP/(rank + support). Compare exact rational values in rank order.
    num,den,best,ties=0,1,0,0
    for n,pos in enumerate(rank,1):
        delta=n*den-num*(pos+gt)
        if delta>0:num,den,best,ties=n,pos+gt,pos,1
        elif not delta:ties+=1
    return D(num)/best,D(num)/gt,best,ties
def equal(s,num,*args):
    if num is None:ok(s in ('','NA'),'missing class',*args)
    else:ok(abs(D(s)-num)<D('5e-15'),'number differs',s,num,*args)
@lru_cache(None)
def labels(dataset,split):
    folder=ROOT/'data'/dataset
    nc=4 if dataset=='belt' else 6
    output={}
    for r in rows(folder/'manifest.csv'):
        if r['split']!=split:continue
        key=r['image']
        f=folder/'labels'/split/Path(key).with_suffix('.txt')
        ok(h(f)==r['label_sha256'] and key not in output,'label',key)
        output[key]=r['group'],parse(f,nc,False)
    return output

COCO_LEVELS=[0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.8999999999999999,0.95]
LEVELS=[(k+10)/20 for k in range(10)]
def floating_box(box,side,coco):
    l,u,r,b,_=box
    x=(l+r)/(4*U);y=(u+b)/(4*U)
    w=(r-l)/(2*U);t=(b-u)/(2*U)
    l=x-w/2;r=x+w/2;u=y-t/2;b=y+t/2
    dx=r-l;dy=b-u
    if coco:
        # bbox evaluation converts the corners to absolute top-left coordinates, width and height.
        l*=side;u*=side;dx*=side;dy*=side
        r=l+dx;b=u+dy
    return l,u,r,b,dx*dy
def matrix64(p,gt,side,coco):
    x,y,z,t,s=floating_box(p,side,coco)
    out=[]
    for _,_,box in gt:
        l,u,r,b,a=floating_box(box,side,coco)
        inter=max(0.,min(z,r)-max(x,l))*max(0.,min(t,b)-max(y,u))
        out.append(inter/(a+s-inter))
    return out
def take64(overlap,used,coco):
    out=0
    if not overlap or max(overlap)<0.5:return out
    for k,t in enumerate(COCO_LEVELS if coco else LEVELS):
        candidates=((x,j if coco else -j,j) for j,x in enumerate(overlap) if x>=t and j not in used[k])
        hit=max(candidates,default=None)
        if hit is not None:
            used[k].add(hit[-1]);out|=1<<k
    return out
def verify_diff(diff,ds,sp,rid,c,score,p,actual,ratios,coco):
    # Only differences at a verified numerical boundary qualify as roundoff.
    distances={}
    for k in range(10):
        if not diff&(1<<k):continue
        margins=[]
        for j,(_,_,g) in enumerate(actual):
            x,y,z,t,s=p;l,u,r,b,a=g
            inter=max(0,min(z,r)-max(x,l))*max(0,min(t,b)-max(y,u))
            union=s+a-inter
            if (inter*20>=union*(k+10))==(ratios[j]>=(COCO_LEVELS if coco else LEVELS)[k]):continue
            margins.append((abs(inter*20-union*(k+10))/(20*union),abs(ratios[j]-LEVELS[k])))
        ok(bool(margins) and max(min(margins))<1e-12,'inspect decision, not simple roundoff',ds,sp,rid,c,score,k)
        distances[k]=min(margins)
    return distances
def changes(seq,coco):
    gained=[];lost=[];gaps=[]
    for j,entry in enumerate((s for s in seq if s[4+coco]>=0),1):
        fixed=entry[4+coco];original=entry[6+coco]
        seen=entry[8+coco]
        for k,v in seen.items():
            ok((fixed^original)&(1<<k),'rank mapping')
            target=gained if fixed&(1<<k) else lost
            target.append(str(50+5*k)+':'+str(j));gaps.append(v)
    return ' '.join(gained),' '.join(lost),max((max(t) for t in gaps),default=0.)
def audit(f,archive):
    idx=load(f);ds=idx['dataset'];sp=idx['split'];rid=idx['id'];local=f.parent
    nc=4 if ds=='belt' else 6
    side=640 if ds=='belt' else 200
    ground=labels(ds,sp)
    if idx['source']=='torch':
        root=ROOT/'analysis/cpu'/idx['model']/sp
        expected=load(root/'complete.json')['hashes']
    else:
        root=ROOT/'board/raw'/rid
        expected={k+'.txt':s for k,s in load(root/'text_hashes.json').items()}
    folder=root/'predictions'
    ok({p.name for p in folder.iterdir()}==set(expected)=={str(Path(q).with_suffix('.txt')) for q in ground},'names',rid)
    seq=defaultdict(list);support=Counter()
    counts=Counter(images=len(ground))
    for name,(group,truth) in sorted(ground.items()):
        fp=folder/Path(name).with_suffix('.txt')
        ok(h(fp)==expected[fp.name],'digest',rid)
        preds=parse(fp,nc,True)
        ok(sum(map(len,preds.values()))<=128,'retained limit')
        for c in range(nc):
            actual=truth[c]
            support[group,c]+=len(actual)
            counts['annotations']+=len(actual)
            project=[set() for _ in range(10)]
            coco=[set() for _ in range(10)]
            primary64=[set() for _ in range(10)]
            reference64=[set() for _ in range(10)]
            for per_image,(score,j,p) in enumerate(preds[c]):
                hits=overlaps(p,actual)
                v=take(hits,project,False) if hits else 0
                w=(take(hits,coco,True) if hits else 0) if per_image<100 else -1
                f64=matrix64(p,actual,side,False);c64=matrix64(p,actual,side,True)
                a=take64(f64,primary64,False)
                b=take64(c64,reference64,True) if per_image<100 else -1
                study=verify_diff(v^a,ds,sp,rid,c,score,p,actual,f64,False) if a!=v else {}
                ref=verify_diff(w^b,ds,sp,rid,c,score,p,actual,c64,True) if b!=w else {}
                counts['study_boundary_events']+=len(study)
                counts['coco_boundary_events']+=len(ref)
                seq[c].append((-score,name,j,group,v,w,a,b,study,ref))
                counts['removed_by_coco_cap']+=int(w==-1)
                counts['detections']+=1
                counts['coco_different_hit_mask']+=int(w!=-1 and v!=w)
    for series in seq.values():series.sort()
    rankfile=local/'ranks.csv'
    ok(h(rankfile)==idx['ranks_sha256'],'ranks')
    matched=rows(rankfile)
    seen=set()
    for r in matched:
        scope=r['scope'];c=int(r['cls']);ident=(rid,scope,c)
        ok(ident not in seen and 0<=c<nc,'id',ident)
        seen.add(ident)
        def entitled(k):
            if scope=='all':return True
            op,g=scope.split('_')
            ok(op in ('omit','only'),'scope')
            return (g==k)==(op=='only')
        pop=sum(cnt for (g,cls),cnt in support.items() if cls==c and entitled(g))
        correct=[u for u in seq[c] if entitled(u[3])]
        n,hit=ranked(correct,False)
        ok(pop==int(r['gt']) and n==int(r['pred']) and n-len({x[0] for x in correct})==int(r['ties']),'support',ident)
        ok(hit==unpack(r['tp_ranks']),'standard hit positions',ident)
        counts['study_series']+=len(hit)
        p,rec,best,n_ties=first_max(hit[0],pop,n)
        equal(r['audit_P'],p,ident)
        equal(r['audit_R'],rec,ident)
        equal(r['f1_score'],-D(correct[best-1][0])/U if best else None,ident)
        counts['tied_positive_f1']+=int(n_ties>1)
        counts['unsupported']+=int(pop==0)
        counts['no_predictions_supported']+=int(pop>0 and not n)
        if scope=='all':
            seen_count,ref=ranked(correct,True)
            ok(int(r['coco_n'])==seen_count,'COCO count',ident)
            ok(ref==unpack(r['coco_ranks']),'COCO hit positions',ident)
            counts['coco_series']+=len(ref)
            x,y,t=changes(correct,0);u,v,z=changes(correct,1)
            archive.append(dict(id=rid,cls=c,name=r['name'],study_gain=x,study_loss=y,coco_gain=u,coco_loss=v,
                            largest_distance=max(t,z),ranks_sha256=idx['ranks_sha256']))
    ok(len(seen)==nc*(15 if ds=='belt' and sp=='test' and idx['mode']=='u8_nhwc' else 1),'scope count',rid)
    counts['class_scopes']=len(seen)
    return dict(id=rid,**counts,index_sha256=h(f),ranks_sha256=h(rankfile))

def paths(partial):
    plan={r['id'] for r in rows(ROOT/'protocol/matrix.csv') if r['phase'] in ('predict','check')}
    plan.update('cpu_'+ds+'_'+g+'_'+sp for ds in ('belt','neu') for g in ('Y','M') for sp in ('test','val'))
    files={p.parent.name:p for p in (ROOT/'records/detection').glob('*/index.json')}
    ok(len(plan)==39 and files and (set(files)<=plan if partial else set(files)==plan),'evaluation matrix')
    return files
ARCHIVE=ROOT/'records/detection/overlap_events.csv'
def collect(partial,write,receipt=None):
    from stat_common import save
    entries=[]
    report=[audit(f,entries) for name,f in sorted(paths(partial).items())]
    counts=Counter()
    for r in report:counts.update({k:v for k,v in r.items() if isinstance(v,int)})
    if write:save(ARCHIVE,entries)
    else:
        present=rows(ARCHIVE)
        ok(present==[{k:str(v) for k,v in t.items()} for t in entries],'changed overlap records')
    if receipt:
        receipt.mkdir(exist_ok=True,parents=True)
        target=receipt/'hit_positions.csv'
        save(target,report)
        result=dict(passed=True,partial=partial,sets=len(report),totals=counts,program=h(Path(__file__)),evidence=h(target),events=h(ARCHIVE))
        (receipt/'audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Coordinate and rank audit',len(report),'evaluations',dict(counts))
def apply_changes(series,limit,adds,losses):
    modified=[set(t) for t in series]
    unique=set()
    for which,value in ((True,adds),(False,losses)):
        for item in value.split():
            level,rank=map(int,item.split(':'))
            k=(level-50)//5
            ok(0<=k<10 and 5*k+50==level and 1<=rank<=limit and (k,rank) not in unique,'event',item)
            ok((rank in modified[k])!=which,'direction',item)
            (modified[k].add if which else modified[k].remove)(rank)
            unique.add((k,rank))
    return [sorted(t) for t in modified],len(unique)
def make(output,partial=False):
    from stat_common import save,avg,almost,fq
    from accuracy_tables import curve
    from check_detections import scalar_curve
    events=rows(ARCHIVE)
    keys={(q['id'],int(q['cls'])):q for q in events}
    ok(len(keys)==len(events),'duplicate audit key')
    out=[]
    for ident,file in sorted(paths(partial).items()):
        meta=load(file);f=file.parent/'ranks.csv'
        dig=h(f);ok(meta['ranks_sha256']==dig,'rank file',ident)
        group={k:meta[k] for k in ('id','dataset','model','mode','source','split')}
        results=[]
        for row in rows(f):
            if row['scope']!='all':continue
            c=int(row['cls']);e=keys.pop((ident,c))
            ok(e['name']==row['name'] and dig==e['ranks_sha256'],'mismatched evidence',ident)
            gt=int(row['gt'])
            measures=dict(name=e['name'],gt=gt,largest_distance=float(e['largest_distance']))
            ok(0<=measures['largest_distance']<1e-12,'overlap boundary',ident)
            for standard in (False,True):
                tag='coco_' if standard else ''
                prefix='coco_' if standard else 'study_'
                count=int(row['coco_n' if standard else 'pred'])
                rank=unpack(row['coco_ranks' if standard else 'tp_ranks'])
                edited,num=apply_changes(rank,count,e[prefix+'gain'],e[prefix+'loss'])
                measures[prefix+'events']=num
                for step,series in [('','original'),('decimal_','edited')]:
                    current=rank if series=='original' else edited
                    full=[]
                    for positions in current:
                        v=curve(positions,count,gt,standard)[0]
                        w=scalar_curve(positions,gt,count,standard)[0]
                        ok(almost(v,w),'independent AP',ident,c,standard)
                        full.append(v)
                    for name,value in [('AP50',full[0]),('AP5095',avg(full) if gt else None)]:
                        k=tag+name
                        if not step:ok(almost(value,fq(row['audit_'+k])),'baseline',ident,c,k)
                        measures[step+k]=value
            ok(measures['study_events']+measures['coco_events']>0 or measures['largest_distance']==0,'no event',ident,c)
            results.append(measures)
        ok(len(results)==(4 if meta['dataset']=='belt' else 6),'classes',ident)
        macro={'name':'macro'}
        for k in results[0]:
            if k=='name':continue
            if k=='gt' or k.endswith('_events'):macro[k]=sum(z[k] for z in results)
            elif k=='largest_distance':macro[k]=max(z[k] for z in results)
            else:macro[k]=avg(z[k] for z in results if z['gt'])
        for r in [macro,*results]:
            for k in ('AP50','AP5095','coco_AP50','coco_AP5095'):
                a=r['decimal_'+k];b=r[k]
                r['change_'+k+'_pp']=100*(a-b) if a is not None else None
            out.append({**group,**r})
    ok(not keys,'extra data sets')
    save(output/'coordinate_check.csv',out)
    print('Stored-coordinate sensitivity',len(out),'rows')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    action=p.add_mutually_exclusive_group()
    action.add_argument('--collect',action='store_true',help='derive the event record from local annotations and detection files')
    action.add_argument('--check-raw',action='store_true',help='compare raw files with the distributed hit positions and event record')
    p.add_argument('--receipt',type=Path)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    a=p.parse_args()
    if a.collect or a.check_raw:collect(a.partial,a.collect,a.receipt)
    make(a.output,a.partial)
