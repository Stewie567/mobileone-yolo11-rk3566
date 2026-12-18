"""Independent scalar re-evaluation of private detection files and public TP positions.
Uses the standard library only. It does not import the primary matcher or statistics code.
"""
import csv,hashlib,math,json,sys,statistics,argparse
from bisect import bisect_right,bisect_left
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1]
def must(x,*problem):
    if not x:raise AssertionError(problem)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as fh:return list(csv.DictReader(fh))
def agrees(x,y):
    if x is None:must(y in ('',None),x,y)
    else:must(y not in ('',None) and abs(float(y)-x)<1e-11,x,y)
def lines(f,n,pred):
    for line in f.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        p=line.split()
        must(len(p)==5+int(pred),f)
        c=int(p[0]);score=float(p[1]) if pred else 1.
        x,y,w,h=map(float,p[-4:])
        must(0<=c<n and .001<=score<=1.000001 and w>0 and h>0,f)
        b=(x-w*.5,y-h*.5,x+w*.5,y+h*.5)
        must(min(b)>=-1e-6 and max(b)<=1.000001 and all(map(math.isfinite,b)),f)
        yield c,score,b
def overlap(a,b):
    w=min(a[2],b[2])-max(a[0],b[0])
    h=min(a[3],b[3])-max(a[1],b[1])
    if min(w,h)<=0:return 0.
    sa=(a[2]-a[0])*(a[3]-a[1])
    sb=(b[2]-b[0])*(b[3]-b[1])
    return w*h/max(1e-12,sa+sb-w*h)
def scalar_curve(rank,ng,nd,standard=False):
    if ng==0:return (None,None,None,-1)
    if not rank:return (0.,0.,0.,0 if nd else -1)
    # Collapse consecutive false positives at a fixed recall into two endpoints.
    # The left end peaks just after a TP. The right end is the last FP before the next TP.
    stop=[k-1 for k in rank[1:]]+[nd]
    start=[(i+1)/pos for i,pos in enumerate(rank)]
    end=[(i+1)/pos for i,pos in enumerate(stop)]
    high=0.
    for k in reversed(range(len(rank))):
        end[k]=max(high,end[k])
        start[k]=max(high,start[k])
        high=start[k]
    if standard:
        levels=[(j+1)/ng for j in range(len(rank))]
        samples=[(start+[0.])[bisect_left(levels,i*.01)] for i in range(101)]
        return statistics.fmean(samples),None,None,-1
    first=[1.]+start+[0.]
    last=[1. if rank[0]==1 else high]+end+[0.]
    xx=[0.]+[(j+1)/ng for j in range(len(rank))]+[1.]
    values=[]
    for i in range(101):
        t=i*.01
        left=bisect_right(xx,t)-1
        if left==len(xx)-1:v=0.
        else:
            w=(t-xx[left])/(xx[left+1]-xx[left])
            v=last[left]*(1-w)+w*first[left+1]
        values.append(v)
    area=math.fsum((l+r)/200 for l,r in zip(values,values[1:]))
    from fractions import Fraction
    best=0;p=r=0.;index=0
    for i,at in enumerate(rank,1):
        a=i/at;b=i/ng;f=Fraction(2*i,at+ng)
        if f>best:p,r,index,best=a,b,at-1,f
    return area,p,r,index

def check_ranks(r):
    ng=int(r['gt']);nd=int(r['pred'])
    for option in ['','coco_']:
        if option and r['scope']!='all':continue
        if option:nd=int(r['coco_n'])
        encoded=r[option+'ranks' if option else 'tp_ranks']
        curves=[]
        for t in encoded.split(';'):
            rank=list(map(int,t.split()))
            must(len(rank)<=ng and all(0<a<=nd for a in rank) and rank==sorted(set(rank)),'invalid ranks')
            curves.append(scalar_curve(rank,ng,nd,standard=bool(option)))
        must(len(curves)==10,'IoUs')
        agrees(curves[0][0],r['audit_'+option+'AP50'])
        agrees(statistics.fmean(v[0] for v in curves) if ng else None,r['audit_'+option+'AP5095'])
        if not option:
            agrees(curves[0][1],r['audit_P']);agrees(curves[0][2],r['audit_R'])
def inspect(folder,base,raw):
    index=json.loads((folder/'index.json').read_text())
    ds=index['dataset'];sp=index['split'];k=index['id']
    data=ROOT/'data'/ds
    must(k==folder.name and digest(data/'manifest.csv')==index['manifest_sha256'],'record source',k)
    manifest=sorted([p for p in rows(data/'manifest.csv') if p['split']==sp],key=lambda p:p['image'])
    keys={ds[0]+sp[0]+str(i).zfill(4):p for i,p in enumerate(manifest)}
    checks=rows(folder/'ranks.csv')
    samples=rows(folder/'images.csv')
    for r in checks:check_ranks(r)
    for s in samples:
        rec=keys[s['image_id']]
        must(rec['group']==s['group'] and rec['boxes']==s['gt'],'support')
        must(0<=int(s['tp25'])<=int(s['pred25'])<=int(s['pred'])<=128 and int(s['tp25'])<=int(s['gt']),'TP limits')
    if sp!='train':must(set(keys)==set(s['image_id'] for s in samples) and len(keys)==len(samples),'images')
    if not raw:return len(checks),len(samples),0
    if index['source']=='rk':pred=base/'board/raw'/k/'predictions'
    else:pred=base/'analysis/cpu'/index['model']/sp/'predictions'
    gt=data/'labels'/sp
    classes=json.loads((data/'audit.json').read_text())['names']
    names={Path(keys[s['image_id']]['image']).stem+'.txt' for s in samples}
    must(names=={p.name for p in pred.iterdir()},'prediction directory mismatch',k)
    allrows=defaultdict(list);support_byid=defaultdict(Counter)
    for s in samples:
        key=s['image_id'];rec=keys[key]
        filename=Path(rec['image']).stem+'.txt'
        must(digest(gt/filename)==rec['label_sha256'] and digest(pred/filename)==s['text_sha256'],'file mismatch')
        labels=defaultdict(list)
        for c,_,box in lines(gt/filename,len(classes),False):
            labels[c].append(box);support_byid[c][key]+=1
        detections=list(lines(pred/filename,len(classes),True))
        must(len(detections)==int(s['pred']) and sum(d[1]>=.25 for d in detections)==int(s['pred25']),'counts',k,key)
        low=min((t[1] for t in detections),default=None)
        must((float(s['lowest']) if s['lowest'] else None)==low and
             sum(t[1]==low for t in detections)==int(s['at_lowest']),'minimum',k,key)
        tp25=0;used=defaultdict(set)
        for pos,(c,score,box) in sorted(enumerate(detections),key=lambda p:-p[1][1]):
            match=[False]*10
            candidates=sorted(enumerate(overlap(box,g) for g in labels[c]),key=lambda e:-e[1])
            for t in range(10):
                for j,v in candidates:
                    if v<(50+t*5)/100.:break
                    if j not in used[c,t]:
                        used[c,t].add(j);match[t]=True
                        break
            tp25+=int(score>=.25 and match[0])
            allrows[c].append((-score,rec['image'],pos,s['group'],match))
        must(tp25==int(s['tp25']),'timely numerator',k,key)
    for c in allrows:allrows[c].sort()
    for r in checks:
        scope=r['scope'];c=int(r['cls'])
        def eligible(g):
            if scope=='all':return True
            return g==scope[5:] if scope.startswith('only_') else g!=scope[5:]
        values=[v for v in allrows[c] if eligible(v[3])]
        ng=sum(v for image,v in support_byid[c].items() if eligible(keys[image]['group']))
        must(ng==int(r['gt']) and len(values)==int(r['pred']),'counts',k,c,scope)
        must(sum(eligible(keys[image]['group']) for image in support_byid[c])==int(r['positive_images']),'positive images',k,c,scope)
        hits=[[] for _ in range(10)]
        for pos,v in enumerate(values,1):
            for j,x in enumerate(v[4]):
                if x:hits[j].append(pos)
        must(hits==[list(map(int,t.split())) for t in r['tp_ranks'].split(';')],'greedy matches',k,scope,c)
        best=scalar_curve(hits[0],ng,len(values))[3]
        agrees(-values[best][0] if best>=0 else None,r['f1_score'])
    return len(checks),len(samples),sum(map(len,allrows.values()))
def run(base,raw=False,match=None):
    dirs=sorted((base/'records/detection').glob('*/index.json'))
    if match:dirs=[p for p in dirs if any(m in p.parent.name for m in match)]
    if not match and base==ROOT:must(len(dirs)==39,'evaluation count',len(dirs))
    must(dirs,'no evidence')
    stats=[inspect(f.parent,base,raw) for f in dirs]
    print('Independent scalar detection audit',len(stats),'sets',sum(r[0] for r in stats),'class scopes',sum(r[1] for r in stats),'images',sum(r[2] for r in stats) if raw else 'ranks only','detections')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',action='store_true')
    ap.add_argument('--trial',default='')
    ap.add_argument('--match',nargs='*',default=[])
    a=ap.parse_args()
    run(ROOT/'smoke'/a.trial if a.trial else ROOT,a.raw,a.match)
