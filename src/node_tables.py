"""Normal conversion diagnostics. Local and cumulative use distinct finite-value denominators."""
import re,argparse
from stat_common import *
METRICS=('cumulative_cos','cumulative_l2','local_cos','local_l2')
GRAPHS=('belt_M_Normal','belt_Y_Normal')
NODES={'belt_M_Normal':['relu','relu_1','relu_2','relu_3','matmul_1_mm','sigmoid'],'belt_Y_Normal':['matmul_1_mm','sigmoid']}
def num(x):
    if x in ('','-','--','NA','None','q_zero'):return None
    v=float(x)
    return v if math.isfinite(v) else None
def parse_report(path):
    rows=[];data=path.read_text(encoding='utf-8-sig')
    require('entire' in data and 'single' in data and 'simulator' in data,'unrecognized RKNN fields')
    for line in data.splitlines():
        m=re.match(r'^\s*\[([^\]]+)\]\s+(\S+)(.*)$',line)
        if not m:continue
        op,node,rest=m.groups()
        fields=rest.replace('|',' ').split()
        if len(fields)==0:fields=['']*4
        require(len(fields)==4,'ambiguous numeric columns',line)
        row=dict(order=len(rows),op=op,node=node)
        for k,x in zip(METRICS,fields):
            v=num(x)
            if v is not None:require(-1<=v<=1 if 'cos' in k else v>=0,'unexpected value',line)
            row[k]=x
        rows.append(row)
    require(rows,'empty node report')
    return rows
def collect(output=ROOT/'records/nodes',graphs=GRAPHS):
    stimuli=read(ROOT/'data/belt/diagnostic.csv')
    require(len(stimuli)==35 and all(x['split']=='val' for x in stimuli),'diagnostics')
    ids=ids_for('belt','val')
    for model in graphs:
        src=sorted((ROOT/'quantization'/model).glob('*/complete.json'))[-1].parent
        doc=read_json(src/'complete.json')
        require(doc['diagnostics']==35 and doc['cfg']['quantized_algorithm']=='normal','diagnostic origin')
        mats=read_json(src/'diagnostic.json')
        require(len(mats)==35 and len(list((src/'nodes').glob('*.txt')))==35,'number of samples')
        output_rows=[];registry=[];template=None
        for i,(meta,row) in enumerate(zip(mats,stimuli)):
            require(all(meta[k]==v for k,v in row.items()),'different diagnostic image',model,i)
            p=src/'nodes'/f'{i:02}.txt'
            data=parse_report(p)
            shape=[(r['order'],r['op'],r['node']) for r in data]
            if template is None:template=shape
            require(shape==template,'node layout',model,i)
            key=ids[row['image']]
            registry.append(dict(model=model,sample=i,image_id=key,image_sha256=meta['sha256'],pixel_sha256=meta['rgb_sha256'],report_sha256=sha(p),model_sha256=doc['rknn_sha256'],onnx_sha256=doc['onnx'],nodes=len(data)))
            output_rows.extend(dict(model=model,sample=i,image_id=key,**r) for r in data)
        save(output/(model+'.csv.gz'),output_rows)
        save(output/(model+'_reports.csv'),registry)
        print(model,len(template),'nodes',len(output_rows),'observations')
def stats(vals):
    x=[num(v) for v in vals]
    z=[v for v in x if v is not None]
    return dict(n=len(z),missing=len(x)-len(z),mean=avg(z) if z else None,sd=sd(z) if len(z)>1 else None,
                minimum=min(z) if z else None,median=float(np.median(z)) if z else None,maximum=max(z) if z else None)
def summarize(output=ROOT/'results',graphs=GRAPHS):
    out=[];plotted=[];ref=None
    for model in graphs:
        samples=read(ROOT/'records/nodes'/(model+'_reports.csv'))
        data=read(ROOT/'records/nodes'/(model+'.csv.gz'))
        ids=[(s['image_id'],s['pixel_sha256']) for s in samples]
        require(len(ids)==len(set(ids))==35 and (ref is None or ref==ids),'shared diagnostics')
        ref=ids
        by_node=groupby(data,['order','op','node'])
        require(all(len(by_node)==int(s['nodes']) for s in samples),'node count')
        for (n,op,node),rows in by_node.items():
            require([r['image_id'] for r in rows]==[s[0] for s in ids] and all(r['model']==model for r in rows),'samples',node)
            u=dict(model=model,order=int(n),op=op,node=node,images=len(rows))
            for k in METRICS:
                stat=stats([r[k] for r in rows])
                u.update({k+'_'+m:t for m,t in stat.items()})
            dif=[]
            for r in rows:
                c,l=num(r['cumulative_cos']),num(r['local_cos'])
                if c is not None and l is not None:dif.append(l-c)
            u.update(paired_n=len(dif),local_minus_cumulative=avg(dif) if dif else None)
            out.append(u)
        for node in NODES[model]:
            matches=[u for u in out if u['model']==model and u['node']==node]
            require(len(matches)==1,'designated node lookup',model,node,len(matches))
            plotted.extend(matches)
    save(output/'nodes.csv',out)
    save(output/'plotted_nodes.csv',plotted)
    for p in plotted:print(p['model'],p['node'],p['cumulative_cos_n'],p['cumulative_cos_mean'],p['local_cos_n'],p['local_cos_mean'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--collect',action='store_true')
    ap.add_argument('--graphs',nargs='+',choices=GRAPHS,default=GRAPHS)
    ap.add_argument('--output',type=Path,default=ROOT/'results')
    a=ap.parse_args()
    if a.collect:collect(graphs=a.graphs)
    summarize(a.output,a.graphs)
