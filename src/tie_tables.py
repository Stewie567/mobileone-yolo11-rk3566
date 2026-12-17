"""Post-hoc sensitivity to the order of images tied at the same class score.
No prediction, within-image order, class decision, suppression or annotation is changed.
"""
import argparse
from stat_common import *
from accuracy_tables import curve, pairs
from check_detections import lines,scalar_curve
KEYS=['id','model','dataset','source','mode','split']
METRICS=['AP50','AP5095']
DATA=ROOT/'records/detection'
RANKS=DATA/'tie_order.csv'
def scalar_reorder(names,ordered,pred,item,review):
    # Independent check from already audited TP positions and the private score files.
    # Sort the primary prediction keys a second time, without repeating box matching.
    rows=[[] for _ in names]
    for i,file in enumerate(ordered):
        path=pred/(Path(file).stem+'.txt')
        require(sha(path)==review[i]['text_sha256'],'prediction file',file)
        for j,(c,s,_) in enumerate(lines(path,len(names),True)):
            rows[c].append((-s,i,j))
    answers=[]
    for rr,prior in zip(rows,item):
        p=sorted(rr)
        q=sorted(range(len(p)),key=lambda j:(p[j][0],-p[j][1],p[j][2]))
        mapped={j+1:r+1 for r,j in enumerate(q)}
        answers.append([sorted(mapped[j] for j in ranks) for ranks in ranksplit(prior['tp_ranks'])])
    return answers
def collect(partial=False):
    from metrics import prepare,load_split
    files=sorted(DATA.glob('*/index.json'))
    require(0<len(files)<=39 and (partial or len(files)==39),'sets')
    out=[]
    for f in files:
        info=read_json(f)
        ds,sp,key=info['dataset'],info['split'],info['id']
        pred=(ROOT/'board/raw'/key if info['source']=='rk' else ROOT/'analysis/cpu'/info['model']/sp)/'predictions'
        names,data=load_split(ROOT,ds,sp,pred)
        by_image=prepare(data,len(names))
        ids=sorted(by_image)
        originals=[r for r in read(f.parent/'ranks.csv') if r['scope']=='all']
        images=read(f.parent/'images.csv')
        require([r['image_id'] for r in images]==[iid(ds,sp,i) for i in range(len(ids))],'ids')
        require([r['name'] for r in originals]==names,'classes')
        scalar=scalar_reorder(names,ids,pred,originals,images)
        for c,r in enumerate(originals):
            seq=[by_image[j][1][c] for j in reversed(ids)]
            scores=np.concatenate([u[1] for u in seq])
            hits=np.concatenate([u[2] for u in seq])[np.argsort(-scores,kind='stable')]
            rev=[(np.flatnonzero(v)+1).tolist() for v in hits.T]
            require(rev==scalar[c],'reversed rank mismatch',key,c)
            require(len(scores)==int(r['pred']) and sum(u[0] for u in seq)==int(r['gt']),'counts')
            byscore=defaultdict(Counter)
            for j,(_,probs,_) in enumerate(seq):
                for p in probs:byscore[p][j]+=1
            shared=[sum(v.values()) for v in byscore.values() if len(v)>1]
            require(len(scores)-len(byscore)==int(r['ties']),'extra equal scores')
            out.append(dict(id=key,cls=c,name=r['name'],images_sha256=info['images_sha256'],ranks_sha256=info['ranks_sha256'],
                            shared_values=len(shared),shared_detections=sum(shared),largest_shared_block=max(shared,default=0),
                            reverse_ranks=rankings(rev)))
    save(RANKS,out)
    print('Independent private check passed',len(files),'sets',len(out),'class comparisons')
def changes(item):
    for k in METRICS:
        a=item[k];b=item['reverse_'+k]
        item['order_'+k+'_pp']=100.*(b-a) if a is not None else None
    return item
def make(output,partial=False):
    ledger=groupby(read(RANKS),['id'])
    require(set(ledger)=={(p.parent.name,) for p in DATA.glob('*/index.json')} and (partial or len(ledger)==39),'scope')
    rows=[];results={}
    for (key,),records in ledger.items():
        meta=read_json(DATA/key/'index.json')
        h={k:meta[k] for k in KEYS}
        old=[r for r in read(DATA/key/'ranks.csv') if r['scope']=='all']
        require([t['name'] for t in old]==[t['name'] for t in records]==class_names(h['dataset']),'class order')
        by_cls=[]
        for t,z in zip(old,records):
            require(z['cls']==t['cls'] and all(z[k]==meta[k] for k in ['images_sha256','ranks_sha256']),'lineage')
            gt=int(t['gt']);n=int(t['pred'])
            orig=ranksplit(t['tp_ranks']);back=ranksplit(z['reverse_ranks'])
            require(list(map(len,orig))==list(map(len,back)),'unchanged TP counts')
            shared=int(z['shared_detections'])
            require(0<=int(z['shared_values'])*2<=shared<=n and 0<=int(z['largest_shared_block'])<=shared,'tie groups')
            if not shared:require(orig==back,'no shared scores')
            u=dict(**h,name=z['name'],images=int(t['images']),gt=gt,pred=n,unique_scores=n-int(t['ties']),
                   shared_values=int(z['shared_values']),shared_detections=shared,largest_shared_block=int(z['largest_shared_block']))
            for label,rank in [('',orig),('reverse_',back)]:
                ap=[curve(x,n,gt)[0] for x in rank]
                require(all(almost(score,scalar_curve(x,gt,n)[0]) for score,x in zip(ap,rank)),'AP agreement')
                u[label+'AP50']=ap[0]
                u[label+'AP5095']=avg(ap) if gt else None
            require(all(almost(u[k],fq(t['audit_'+k])) for k in METRICS),'primary scores',key)
            by_cls.append(changes(u))
        summary=dict(**h,name='macro',images=by_cls[0]['images'])
        for k in ['gt','pred','unique_scores','shared_values','shared_detections']:
            summary[k]=sum(v[k] for v in by_cls)
        summary['largest_shared_block']=max(v['largest_shared_block'] for v in by_cls)
        for prefix in ['','reverse_']:
            for k in METRICS:summary[prefix+k]=avg(v[prefix+k] for v in by_cls if v['gt'])
        rows.extend([changes(summary),*by_cls])
        results[key]=summary
    contrasts=[]
    for first,second,label in pairs():
        if (first not in results or second not in results) and partial:continue
        a=results[first];b=results[second]
        require(all(a[k]==b[k] for k in ['dataset','split','images','gt']),'source pair')
        v=dict(contrast=label,model=a['model'],reference=b['model'],mode=a['mode'],split=a['split'],id=first,reference_id=second)
        for k in METRICS:
            forward=(a[k]-b[k])*100;reverse=(a['reverse_'+k]-b['reverse_'+k])*100
            check=a['order_'+k+'_pp']-b['order_'+k+'_pp']
            require(almost(check,reverse-forward),'paired difference')
            v[k+'_pp']=forward;v['reverse_'+k+'_pp']=reverse;v['order_'+k+'_pp']=reverse-forward
        contrasts.append(v)
    save(output/'tie_order.csv',rows)
    if contrasts:save(output/'tie_paired.csv',contrasts)
    print('Order sensitivity',len(ledger),'sets',len(rows),'scores',len(contrasts),'paired means')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--collect',action='store_true')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    args=p.parse_args()
    if args.collect:collect(args.partial)
    make(args.output,args.partial)
