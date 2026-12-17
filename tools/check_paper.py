"""Recalculate the public number index without access to a manuscript or a model."""
import argparse,csv,gzip,hashlib,json,math,re,sys,statistics
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP, localcontext
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def check(x,*reason):
    if not x:raise ValueError(reason)
@lru_cache(None)
def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8-sig',newline='') as f:
        c=csv.DictReader(f)
        a=list(c)
    check(a and len(set(c.fieldnames))==len(c.fieldnames),'invalid or empty',p.name)
    return a
def number(x):
    d=Decimal(str(x))
    check(d.is_finite(),'invalid number')
    return d
def evaluate(x,root,tables,level=0):
    check(level<10,'nested expression')
    if type(x) in [float,int]:return number(x)
    if 'op' in x:
        check(set(x)=={'op','terms'} and len(x['terms'])==(1 if x['op']=='abs' else 2),'operation',x)
        v=[evaluate(t,root,tables,level+1) for t in x['terms']]
        if None in v:return None
        if x['op']=='abs':return abs(v[0])
        a,b=v
        if x['op']=='minus':return a-b
        if x['op']=='divide':return a/b
        if x['op']=='product':return a*b
        if x['op']=='sum':return a+b
        if x['op']=='power':
            check(abs(b)<=100 and int(b)==b,'exponent')
            return a**int(b)
        raise ValueError(x['op'])
    check(set(x)=={'table','field','where','how'},'syntax')
    key=x['table']
    check(re.fullmatch(r'(?:results|records|data|protocol)/[0-9A-Za-z_./-]+\.csv(?:\.gz)?',key) and '..' not in key,'path',key)
    file=(tables/Path(key).name if key.startswith('results/') else root/key).resolve()
    check(tables in file.parents or root in file.parents,'source path')
    group=x['where']
    data=[r[x['field']] for r in read(file) if not any(r[k]!=v for k,v in group.items())]
    check(data,'scope',x)
    f=x['how']
    if f=='unique':return Decimal(len(set(data)))
    if f=='rows':return Decimal(len(data))
    if f=='one':
        check(len(data)==1,'ambiguous lookup',x)
        return None if data[0] in ('','NA') else number(data[0])
    values=list(map(number,data))
    if f=='sum':return sum(values)
    if f=='mean':return sum(values)/len(values)
    if f=='sd':
        center=sum(values)/len(values)
        return (sum((v-center)**2 for v in values)/(len(values)-1)).sqrt()
    if f=='min':return min(values)
    if f=='max':return max(values)
    if f=='min_abs':return min(map(abs,values))
    if f=='max_abs':return max(map(abs,values))
    raise ValueError(('operation',f))
def format_expected(n,v):
    if n is None:return 'NA'
    places=int(v['decimals'])
    check(0<=places<=12 and v['signed'] in ('1','0') and v['grouping'] in ('0','1'),'format')
    m=abs(n).quantize(Decimal('1e-'+str(places)),rounding=ROUND_HALF_UP)
    sign='' if not m else '−' if n<0 else '+' if v['signed']=='1' else ''
    raw=format(m,'f')
    a,d,b=raw.partition('.')
    if v['grouping']=='1':a=f'{int(a):,}'
    return sign+a+d+b
def figure_audit(root,tables):
    meta=json.loads((root/'analysis/figure_spec.json').read_text(encoding='utf8'))
    source=root/'analysis/figure_sources.csv'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    check(meta['source_index_sha256']==sha(source) and meta['script_sha256']==sha(root/'analysis/figures.py'),'figure sources')
    ordered={'1':'abc','2':'ab','3':['full'],'4':'abc','S1':'ab','S2':'ab'}
    expected=[('Fig_'+k,p) for k,panels in ordered.items() for p in panels]
    index=read(source)
    check([(i['figure'],i['panel']) for i in index]==expected,'panel inventory')
    check([x['figure'] for x in meta['figures']]==['Fig_'+x for x in ordered],'figure inventory')
    matched=0
    for f in meta['figures']:
        key=f['figure'];group=[row for row in index if row['figure']==key]
        check(all(row['renderer']=='analysis/figures.py' and row['function']=='figure_'+key.split('_')[1] for row in group),'renderer',key)
        inputs=set(p for row in group for p in row['source'].split('|'))
        reference={p.replace('tables/','results/'):v for p,v in f['inputs'].items()}
        check(inputs==set(reference),'input list',key)
        valid={key+s for s in ('.eps','.svg','.pdf','.png','_300.png')}
        check(set(f['sha256'])==valid and all(re.fullmatch('[a-f0-9]{64}',v) for v in f['sha256'].values()),'output inventory',key)
        for p in sorted(inputs):
            check(re.fullmatch(r'(?:results|records|data|protocol)/[0-9A-Za-z_./-]+\.csv(?:\.gz)?',p) and '..' not in p,'input location')
            file=(root/p).resolve()
            check(root in file.parents and file.is_file() and sha(file)==reference[p],'input digest',p)
            if p.startswith('results/') and (tables/file.name).resolve()!=file:
                other=tables/file.name
                original,regenerated=read(file),read(other)
                check(len(original)==len(regenerated),'row count',p)
                for a,b in zip(original,regenerated):
                    check(list(a)==list(b),'columns',p)
                    for name,val in a.items():
                        if val!=b[name]:
                            check(math.isclose(float(val),float(b[name]),abs_tol=1e-11,rel_tol=1e-12),'figure data',p,name)
            matched+=1
    return {'figures':len(ordered),'panels':len(index),'source_checks':matched}
def audit(root,tables,index,partial=False):
    records=read(index);by=Counter();missing=0;maxerr=Decimal(0)
    with localcontext() as ctx:
        ctx.prec=46
        for i,row in enumerate(records,1):
            check(row['id']=='N'+str(i).zfill(5),'identifier',i)
            expr=json.loads(row['expression'])
            check(isinstance(expr,dict) and '"table"' in row['expression'],'missing evidence',i)
            exact=evaluate(expr,root,tables)
            by[row['location']]+=1
            if exact is None:
                check(row['unrounded']=='','missing value',i)
                missing+=1
            else:
                x=number(row['unrounded']);error=abs(x-exact);maxerr=max(error,maxerr)
                check(error<=Decimal('2e-10')+abs(exact)*Decimal('2e-13'),'value',row['id'],x,exact)
            text=format_expected(exact,row)
            check(text==row['displayed'],'rounding',i,exact,text,row['displayed'])
    fig={}
    if not partial:
        for k in ['T'+str(i) for i in range(1,5)]+['S'+str(i) for i in range(1,12)]:
            check(by[k]>0,'unrepresented table',k)
        for k in ['Abstract','Results','Discussion','Highlights']:
            check(by[k]>0,'unrepresented text',k)
        check(len(read(tables/'lineage.csv'))==244,'measurement lineage')
        fig=figure_audit(root,tables)
    return dict(checked=len(records),undefined=missing,max_unrounded_difference=float(maxerr),sections=dict(by),index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),**fig)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tables',type=Path,default=ROOT/'results')
    p.add_argument('--index',type=Path,default=ROOT/'analysis/paper_values.csv')
    p.add_argument('--receipt',type=Path)
    p.add_argument('--partial',action='store_true',help='audit a subset while developing a new analysis')
    args=p.parse_args()
    summary=audit(ROOT,args.tables.resolve(),args.index.resolve(),args.partial)
    if args.receipt:args.receipt.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print('Verified tabulated and in-text numbers',json.dumps(summary,sort_keys=True))
