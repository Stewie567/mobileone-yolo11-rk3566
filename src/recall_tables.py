"""Post hoc decomposition of the study interpolation convention, with unchanged matched ranks."""
from stat_common import *
import argparse
def decompose(rank,n,ng):
    if not ng:return None,None
    if not rank:return 0.,0.
    require(rank==sorted(set(rank)) and 1<=rank[0]<=rank[-1]<=n and len(rank)<=ng,'ranks')
    hit=np.zeros(n)
    hit[np.array(rank)-1]=1.
    tp=np.cumsum(hit)
    x=np.r_[0.,tp/ng,1.]
    p=np.r_[1.,tp/np.arange(1,n+1),0.]
    grid=np.arange(101)
    y=np.interp(np.linspace(0.,1.,101),x,np.maximum.accumulate(p[::-1])[::-1])
    y[[0,-1]]*=.5
    return float(y.sum()*.01),float(y[grid*ng>100*len(rank)].sum()*.01)
def make(output,partial=False):
    rows=[]
    scores=read(output/'accuracy.csv')
    require(partial or len(scores)==39,'evaluation inventory')
    keys=['id','dataset','model','mode','source','split']
    fields=['recall50','AP50','tail_AP50','AP5095','tail_AP5095','coco_AP50','coco_AP5095']
    for doc in scores:
        header={k:doc[k] for k in keys}
        source=ROOT/'records/detection'/doc['id']/'ranks.csv'
        rr=[r for r in read(source) if r['scope']=='all']
        require([r['name'] for r in rr]==class_names(doc['dataset']),'categories')
        parts=[]
        for r in rr:
            n=int(r['pred']);ng=int(r['gt']);groups=ranksplit(r['tp_ranks'])
            values=[decompose(g,n,ng) for g in groups]
            z=dict(**header,name=r['name'],gt=ng,pred=n,matches50=len(groups[0]),recall50=len(groups[0])/ng if ng else None,
                   AP50=values[0][0],tail_AP50=values[0][1],AP5095=avg(x for x,y in values) if ng else None,
                   tail_AP5095=avg(y for x,y in values) if ng else None,
                   coco_AP50=fq(r['audit_coco_AP50']),coco_AP5095=fq(r['audit_coco_AP5095']))
            for t in ['AP50','AP5095']:
                require(almost(z[t],fq(r['audit_'+t])),'full score',doc['id'],r['name'],t)
                if ng:require(0<=z['tail_'+t]<=z[t]+1e-12,'grid contribution')
            parts.append(z)
        macro=dict(**header,name='macro',**{k:sum(x[k] for x in parts) for k in ('gt','pred','matches50')},
                   **{k:avg(x[k] for x in parts if x['gt']) for k in fields})
        for k in ('AP50','AP5095','coco_AP50','coco_AP5095'):
            require(almost(macro[k],float(doc[k])),'summary',k)
        rows.extend([macro,*parts])
    save(output/'recall_support.csv',rows)
    print('Recall and interpolation',len(scores),'evaluations',len(rows),'rows')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'results')
    p.add_argument('--partial',action='store_true')
    opts=p.parse_args()
    make(opts.output,opts.partial)
