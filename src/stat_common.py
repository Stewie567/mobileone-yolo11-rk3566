"""Small, deterministic readers and writers for evidence and derived tables."""
from pathlib import Path
import csv,json,hashlib,math,io,gzip,os
from collections import defaultdict,Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def require(v,*why):
    if not v:raise ValueError(why)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read_json(p):return json.loads(Path(p).read_text(encoding='utf8'))
def dump(p,info):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    p.write_bytes((json.dumps(info,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode())
def read(p):
    p=Path(p)
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def save(p,rows):
    p=Path(p)
    require(len(rows)>0,'empty table',p)
    p.parent.mkdir(parents=True,exist_ok=True)
    for r in rows:
        for k,x in r.items():
            if isinstance(x,(float,np.floating)):require(math.isfinite(x),p,k,x)
    names=list(dict.fromkeys(k for r in rows for k in r))
    f=io.StringIO(newline='')
    o=csv.DictWriter(f,fieldnames=names,lineterminator='\n')
    o.writeheader();o.writerows(rows)
    data=f.getvalue().encode()
    if p.suffix=='.gz':
        with p.open('wb') as stream,gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0,compresslevel=9) as gz:
            gz.write(data)
    else:p.write_bytes(data)
def groupby(rows,keys):
    g=defaultdict(list)
    for r in rows:g[tuple(r[k] for k in keys)].append(r)
    return dict(g)
def lookup(rows,keys):
    g=groupby(rows,keys)
    require(all(len(v)==1 for v in g.values()),'nonunique',keys)
    return {k:v[0] for k,v in g.items()}
def avg(xs):return float(np.mean(list(xs)))
def sd(xs):return float(np.std(list(xs),ddof=1))
def fq(x):return float(x) if x not in ('',None,'NA') else None
def almost(a,b,tol=1e-12):
    if a is None or b is None:return a is None and b is None
    return abs(float(a)-float(b))<=tol
def iid(ds,split,i):return ds[0]+split[0]+f'{i:04d}'
def ids_for(ds,split):
    manifest=read(ROOT/'data'/ds/'manifest.csv')
    return {name:iid(ds,split,i) for i,name in enumerate(sorted(x['image'] for x in manifest if x['split']==split))}
def ref_id(m,split,mode='u8_nhwc'):
    return ('predict' if mode=='u8_nhwc' else 'check')+'_'+m+'_'+split+'_'+mode+'_r1'
def cpu_id(tag,split):return 'cpu_'+tag+'_'+split
def project(m):return m.split('_')[0]
def matrix():return read(ROOT/'protocol/matrix.csv')
def models():return read(ROOT/'protocol/models.csv')
def class_names(ds):
    return read_json(ROOT/'data'/ds/'audit.json')['names']
def rankings(good):
    return ';'.join(' '.join(map(str,q)) for q in good)
def ranksplit(text):
    r=[[int(i) for i in x.split()] for x in text.split(';')]
    require(len(r)==10,'IoU grid')
    return r
