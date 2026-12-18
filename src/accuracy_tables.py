"""Regenerate all detection scores, group sensitivities and paired changes from ranked TP positions."""
from stat_common import *
import argparse
SCORES=('P','R','AP50','AP5095')
def curve(rank,n,gt,coco=False):
    require(0<=len(rank)<=min(n,gt) and sorted(set(rank))==rank,'TP ranks')
    if rank:require(1<=rank[0]<=rank[-1]<=n,'rank limits')
    if not gt:return (None,None,None)
    if not rank:return (0.,0.,0.)
    hits=np.zeros(n)
    hits[np.array(rank)-1]=1
    tp=np.cumsum(hits)
    r=tp/gt
    p=tp/np.arange(1,n+1)
    # Compare TP/(support+rank) exactly. A strict increase preserves the first maximum.
    z=rank[0]-1; a=1
    for i,pos in enumerate(rank,1):
        if int(i)*(int(gt)+int(z)+1)>int(a)*(int(gt)+int(pos)):
            z=pos-1;a=i
    grid=np.linspace(0.,1.,101)
    if coco:
        at=np.searchsorted(r,grid,side='left')
        ap=float(np.r_[np.maximum.accumulate(p[::-1])[::-1],0.][at].mean())
    else:
        x=np.r_[0.,r,1.]
        upper=np.maximum.accumulate(np.r_[1.,p,0.][::-1])[::-1]
        y=np.interp(grid,x,upper)
        ap=float((.5*(y[0]+y[-1])+y[1:-1].sum())/100)
    return ap,float(p[z]),float(r[z])
def metrics(row,coco=False):
    rank=ranksplit(row['coco_ranks' if coco else 'tp_ranks'])
    n=int(row['coco_n' if coco else 'pred'])
    ng=int(row['gt'])
    a=[curve(q,n,ng,coco) for q in rank]
    values={'AP50':a[0][0],'AP5095':avg(y[0] for y in a) if ng else None}
    if coco:values={'coco_'+k:v for k,v in values.items()}
    else:values.update(P=a[0][1],R=a[0][2])
    for k,v in values.items():require(almost(v,fq(row['audit_'+k])),'rank reproduction',k,v,row['audit_'+k],row['name'],row['scope'])
    return values

def score_dir(folder):
    k=read_json(folder/'index.json')
    require(folder.name==k['id'],'source')
    names=class_names(k['dataset'])
    for t in ['ranks','images']:require(sha(folder/(t+'.csv'))==k[t+'_sha256'],'hash',t,k['id'])
    head={x:k[x] for x in ['id','dataset','model','source','split','mode']}
    groups=groupby(read(folder/'ranks.csv'),['scope'])
    for (scope,),rows in groups.items():
        require([r['name'] for r in rows]==names,'class mapping',k['id'])
        require(len({(r['images'],r['groups']) for r in rows})==1,'scope',k['id'])
        info=dict(**head,scope=scope,images=int(rows[0]['images']),groups=int(rows[0]['groups']) if rows[0]['groups'] else '')
        cr=[]
        for i,r in enumerate(rows):
            require(int(r['cls'])==i,'id',k['id'])
            p=dict(**info,cls=i,name=r['name'],positive_images=int(r['positive_images']),gt=int(r['gt']),pred=int(r['pred']),ties=int(r['ties']),**metrics(r),f1_score=fq(r['f1_score']))
            if scope=='all':p.update(metrics(r,True))
            cr.append(p)
        has=[p for p in cr if p['gt']>0]
        require(len(has)>0,'support',k['id'])
        summary=dict(**info,gt=sum(p['gt'] for p in cr),pred=sum(p['pred'] for p in cr),supported=len(has),class_set='|'.join(p['name'] for p in has))
        if scope=='all':
            samples=read(folder/'images.csv')
            require(len(samples)==summary['images']==len({s['image_id'] for s in samples}),'image total')
            require(all(summary[x]==sum(int(s[x]) for s in samples) for x in ['gt','pred']),'sample sums')
            summary['zero_images']=sum(int(s['pred'])==0 for s in samples)
            require(summary['zero_images']==k['zero_output'],'zero detections')
            summary.update({x:avg(p[x] for p in has) for x in ['coco_AP50','coco_AP5095']})
        # Keep the primary class denominator fixed in group sensitivity analyses.
        if scope=='all' or len(has)==len(names):
            summary.update({x:avg(p[x] for p in has) for x in SCORES})
        else:summary.update({x:None for x in SCORES})
        if k['dataset']=='belt' and k['split']=='test':
            for x in ['AP50','AP5095']:
                summary['foreign_block_'+x]=avg(p[x] for p in cr[:2]) if all(p['gt'] for p in cr[:2]) else None
        yield summary,cr

def pairs():
    for row in models():
        model=row['model'];tag=row['training'];v=row['variant']
        for split in (['test'] if project(tag)=='belt' else ['test','val']):
            if project(tag)=='belt' and v!='FP':
                yield ref_id(model,split),ref_id(tag+'_FP',split),'vs_FP'
            if v=='MMSE':yield ref_id(model,split),ref_id(tag+'_Normal',split),'MMSE_minus_Normal'
            if v=='H6':yield ref_id(model,split),ref_id(tag+'_MMSE',split),'H6_minus_MMSE'
            yield ref_id(model,split),cpu_id(tag,split),'vs_Torch'
    for s in matrix():
        if s['phase']=='check':
            yield s['id'],ref_id(s['model'],s['split']),'input_minus_default'
def comparison(macro,classes):
    overall=lookup(macro,['id','scope'])
    cls=lookup(classes,['id','scope','cls'])
    for a,b,kind in pairs():
        for key,r in overall.items():
            if key[0]!=a or (b,key[1]) not in overall:continue
            h=overall[b,key[1]]
            common=['dataset','split','scope','images','groups','gt','supported','class_set']
            require(all(r[k]==h[k] for k in common),'pair scope',a,b)
            require(r['model'].split('_')[:2]==h['model'].split('_')[:2],'architecture',a,b)
            head=dict(contrast=kind,model=r['model'],reference=h['model'],mode=r['mode'],reference_mode=h['mode'],**{k:r[k] for k in common if k!='gt'},id=a,reference_id=b)
            for i in [-1]+list(range(len(class_names(r['dataset'])))):
                n,t=(r,h) if i==-1 else (cls[a,key[1],i],cls[b,key[1],i])
                name='macro' if i==-1 else n['name']
                require(n['gt']==t['gt'],'same boxes',a,b)
                out=dict(**head,name=name,gt=n['gt'])
                for z in ['AP50','AP5095','foreign_block_AP50','foreign_block_AP5095','coco_AP50','coco_AP5095']:
                    if z in n and z in t:
                        require((n[z] is None)==(t[z] is None),'missing support')
                        out[z+'_pp']=100*(n[z]-t[z]) if n[z] is not None else None
                yield out
def make_tables(base=ROOT,output=None,partial=False):
    top=base/'records/detection'
    macro=[];classes=[]
    keys=[r['id'] for r in matrix() if r['phase'] in ['predict','check']]
    keys.extend(cpu_id(tag,sp) for tag in dict.fromkeys(r['training'] for r in models()) for sp in ('test','val'))
    current={x.name for x in top.iterdir() if x.is_dir()}
    if partial:keys=[k for k in keys if k in current]+sorted(current-set(keys))
    else:require(set(keys)==current and len(keys)==39,'detection runs',set(keys)^current)
    for key in keys:
        for s,cr in score_dir(top/key):
            if not partial and s['scope']=='all':
                n=3 if s['dataset']=='belt' and s['split']=='val' else len(class_names(s['dataset']))
                require(s['supported']==n,'class support')
                require(s['gt']=={('belt','test'):448,('belt','val'):1084,('neu','test'):407,('neu','val'):430}[s['dataset'],s['split']],'gt',key)
            macro.append(s);classes.extend(cr)
    delta=list(comparison(macro,classes))
    if not partial:
        require(len(macro)==39+12*14,'group analyses')
        require(len([r for r in classes if r['scope']=='all' and r['dataset']=='belt' and r['source']=='rk' and r['mode']=='u8_nhwc'])==48,'belt classes')
        require(all(r['AP50'] is None and r['foreign_block_AP50'] is not None and r['groups']==6 for r in macro if r['scope']=='omit_0004'),'ineligible leave-out')
    dest=output or base/'results'
    for k,t in [('accuracy',macro),('per_class',classes),('paired',delta)]:
        for is_all,name in [(True,k),(False,'group_'+k)]:
            rows=[r for r in t if (r['scope']=='all')==is_all]
            if rows:save(dest/(name+'.csv'),rows)
    print('Verified ranked evidence',len(keys),'evaluations',len(macro),'scopes',len(classes),'class rows',len(delta),'paired changes')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trial',default='')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    make_tables(ROOT/'smoke'/a.trial if a.trial else ROOT,a.output,a.partial or bool(a.trial))
