"""Recompute detection scores and group sensitivities from ranked true-positive positions."""
from stat_common import *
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

def score_dir(k,scopes,samples):
    names=CLASSES
    head={x:k[x] for x in ['id','dataset','model','source','split','mode']}
    groups=groupby(scopes,['scope'])
    for (scope,),rows in groups.items():
        require([r['name'] for r in rows]==names,'class mapping',k['id'])
        require(len({(r['images'],r['groups']) for r in rows})==1,'scope',k['id'])
        info=dict(**head,scope=scope,images=int(rows[0]['images']),groups=int(rows[0]['groups']) if rows[0]['groups'] else '')
        cr=[]
        for i,r in enumerate(rows):
            require(int(r['cls'])==i,'id',k['id'])
            p=dict(**info,cls=i,name=r['name'],positive_images=int(r['positive_images']),gt=int(r['gt']),pred=int(r['pred']),ties=int(r['ties']),**metrics(r),f1_score=fq(r['f1_score']))
            if r['coco_n']!='':p.update(metrics(r,True))
            cr.append(p)
        has=[p for p in cr if p['gt']>0]
        require(len(has)>0,'support',k['id'])
        summary=dict(**info,gt=sum(p['gt'] for p in cr),pred=sum(p['pred'] for p in cr),supported=len(has),class_set='|'.join(p['name'] for p in has))
        if scope=='all':
            require(len(samples)==summary['images']==len({s['image_id'] for s in samples}),'image total')
            require(all(summary[x]==sum(int(s[x]) for s in samples) for x in ['gt','pred']),'sample sums')
            summary['zero_images']=sum(int(s['pred'])==0 for s in samples)
            require(summary['zero_images']==int(k['zero_output']),'zero detections')
        if 'coco_AP50' in cr[0]:
            summary.update({x:avg(p[x] for p in has) for x in ['coco_AP50','coco_AP5095']})
        summary.update({'supported_'+field:avg(p[field] for p in has) for field in SCORES})
        # Keep the primary class denominator fixed in group sensitivity analyses.
        if scope=='all' or len(has)==len(names):
            summary.update({x:avg(p[x] for p in has) for x in SCORES})
        else:summary.update({x:None for x in SCORES})
        if k['dataset']=='belt' and k['split']=='test':
            for x in ['AP50','AP5095']:
                summary['foreign_block_'+x]=avg(p[x] for p in cr[:2]) if all(p['gt'] for p in cr[:2]) else None
        yield summary,cr


def run(base,output):
    index=read(base/'detection/index.csv')
    ranks=groupby(read(base/'detection/ranks.csv.gz'),['id'])
    images=groupby(read(base/'detection/images.csv.gz'),['id'])
    require(len(index)==27 and set(images)==set(ranks)=={(k['id'],) for k in index},'evaluation set')
    manifest=lookup(read(base/'partition.csv'),['image_id'])
    macro=[];classes=[];retained=[]
    for meta in index:
        key=meta['id']
        rows=images[key,]
        for r in rows:
            original=manifest[r['image_id'],]
            require(original['split']==meta['split'] and original['boxes']==r['gt'],'support',key)
            require(0<=int(r['tp25'])<=min(int(r['gt']),int(r['pred25'])) and int(r['pred25'])<=int(r['pred'])<=128,'matches',key)
        for score,per_class in score_dir(meta,ranks[key,],rows):
            scope=score['scope']
            take=rows
            if scope!='all':
                action,group=scope.split('_',1)
                require(action in {'only','omit'},'group selection')
                take=[r for r in rows if (manifest[r['image_id'],]['group']==group)==(action=='only')]
            require(len(take)==score['images'],'scope size',key,scope)
            for c in per_class:
                require(sum(int(manifest[r['image_id'],][c['name']]) for r in take)==c['gt'],'class support',key,scope)
            macro.append(score);classes.extend(per_class)
        scores=[float(r['lowest']) for r in rows if r['lowest']]
        lo=min(scores) if scores else None
        require(all((int(r['pred'])==0)==(r['lowest']=='')==(int(r['at_lowest'])==0) and 0<=int(r['at_lowest'])<=int(r['pred'])<=128 for r in rows),'score counts')
        retained.append(dict(**{k:meta[k] for k in ('id','dataset','model','split','source','mode')},images=len(rows),empty_images=len(rows)-len(scores),
            cap_images=sum(int(r['pred'])==128 for r in rows),minimum=lo,at_minimum=sum(int(r['at_lowest']) for r in rows if r['lowest'] and float(r['lowest'])==lo),
            **{k:sum(int(r[k]) for r in rows) for k in ('pred','pred25','tp25')}))
    for k,t in [('accuracy',macro),('per_class',classes)]:
        save(output/(k+'.csv'),[r for r in t if r['scope']=='all'])
        save(output/('group_'+k+'.csv'),[r for r in t if r['scope']!='all'])
    save(output/'retained_scores.csv',retained)
