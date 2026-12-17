"""Score an exact image set. AP uses linear interpolation of an upper envelope."""
import numpy as np
import csv,hashlib,math,json
from pathlib import Path
thresholds=np.arange(50,96,5,dtype=float)/100.0
def readboxes(p,nc,prediction):
    out=[]
    if not p.is_file():raise FileNotFoundError(p)
    for n,line in enumerate(p.read_text(encoding='utf-8-sig').splitlines()):
        tok=line.split()
        if not tok:continue
        if len(tok)!=(6 if prediction else 5):raise ValueError((p,n,'number of fields'))
        cls=int(tok[0])
        score=float(tok[1]) if prediction else 1.
        x,y,w,h=map(float,tok[-4:])
        if not (0<=cls<nc and .001<=score<=1.000001 and w>0 and h>0 and min(x-w/2,y-h/2)>=-1e-6 and max(x+w/2,y+h/2)<=1.000001 and all(map(math.isfinite,[x,y,w,h,score]))):
            raise ValueError((p,n,line))
        out.append((cls,score,x-w/2,y-h/2,x+w/2,y+h/2))
    if prediction and len(out)>128:raise ValueError((p,'count over cap'))
    return np.asarray(out,dtype=float).reshape(-1,6)
def load_split(root,dataset,split,detections,subset=None):
    d=Path(root)/'data'/dataset
    meta={r['image']:r for r in csv.DictReader((d/'manifest.csv').open(encoding='utf8')) if r['split']==split}
    if subset is not None:meta={name:meta[name] for name in subset}
    names=json.loads((d/'audit.json').read_text())['names']
    files={Path(name).stem+'.txt' for name in meta}
    if len(files)!=len(meta) or not files:raise ValueError('invalid ID set')
    pred=Path(detections)
    seen={x.name for x in pred.iterdir() if x.is_file()}
    if files!=seen:raise ValueError(('prediction file set mismatch',sorted(files-seen)[:5],sorted(seen-files)[:5]))
    data={}
    for name in sorted(meta):
        r=meta[name]
        x=Path(name).stem+'.txt'
        lab=d/'labels'/split/x
        if hashlib.sha256(lab.read_bytes()).hexdigest()!=r['label_sha256']:raise ValueError('label hash '+x)
        gt=readboxes(lab,len(names),False);pr=readboxes(pred/x,len(names),True)
        if len(gt)!=int(r['boxes']):raise ValueError('support '+x)
        data[name]=(gt,pr,r['group'])
    return names,data
def iou(a,b):
    # Shape n_pred x n_gt, continuous normalized coordinates.
    diag=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    inter=diag[:,:,0]*diag[:,:,1]
    return inter/np.maximum(np.prod(a[:,2:]-a[:,:2],1)[:,None]+np.prod(b[:,2:]-b[:,:2],1)[None,:]-inter,1e-12)
def image_matches(gt,pred,nc):
    result={}
    for c in range(nc):
        g=gt[gt[:,0]==c,2:]
        p=pred[pred[:,0]==c]
        p=p[np.argsort(-p[:,1],kind='stable')]
        yes=np.zeros((len(p),len(thresholds)),bool)
        if len(g) and len(p):
            mat=iou(p[:,2:],g)
            eligible=np.flatnonzero(np.max(mat,axis=1)>=thresholds[0])
            used=np.zeros((len(thresholds),len(g)),bool)
            t=np.arange(len(thresholds))
            for k in eligible:
                ov=np.where(used,-1.,mat[k])
                j=np.argmax(ov,axis=1)
                hits=ov[t,j]>=thresholds
                yes[k]=hits;used[t[hits],j[hits]]=True
        result[c]=(len(g),p[:,1],yes)
    return result
def prepare(data,nc):
    return {n:(group,image_matches(gt,pred,nc)) for n,(gt,pred,group) in data.items()}
def ap101(rec,prec):
    if len(rec)==0:return 0.
    x=np.r_[0.,rec,1.];y=np.maximum.accumulate(np.r_[1.,prec,0.][::-1])[::-1]
    vals=np.interp(np.linspace(0,1,101),x,y)
    return float(np.sum((vals[1:]+vals[:-1])*.005))
def summarize(names,prep,selection=None,allow_missing=False):
    keys=sorted(prep if selection is None else selection)
    if not keys:raise ValueError('empty set')
    rows=[]
    for c,cl in enumerate(names):
        records=[prep[k][1][c] for k in keys]
        support=sum(r[0] for r in records)
        scores=np.concatenate([r[1] for r in records])
        order=np.argsort(-scores,kind='stable')
        tp=np.concatenate([r[2] for r in records])[order]
        row=dict(cls=c,name=cl,images=len(keys),positive_images=sum(r[0]>0 for r in records),gt=support,pred=len(scores))
        if support==0:
            row.update(P=None,R=None,AP50=None,AP5095=None,F1_score_threshold=None)
            if not allow_missing:raise ValueError(('unsupported class',cl))
        else:
            ctp=tp.cumsum(0)
            recall=ctp/support
            precision=ctp/np.arange(1,len(tp)+1)[:,None]
            aps=[ap101(recall[:,i],precision[:,i]) for i in range(len(thresholds))]
            if len(tp):
                p,r=precision[:,0],recall[:,0]
                k=int(np.argmax(2*p*r/np.maximum(1e-12,p+r)))
                P,R,cut=float(p[k]),float(r[k]),float(scores[order[k]])
            else:P,R,cut=0.,0.,None
            row.update(P=P,R=R,AP50=aps[0],AP5095=float(np.mean(aps)),F1_score_threshold=cut)
        rows.append(row)
    valid=[r for r in rows if r['gt']]
    allrow=dict(images=len(keys),groups=len({prep[k][0] for k in keys}),gt=sum(r['gt'] for r in rows),pred=sum(r['pred'] for r in rows),supported=len(valid),class_set='|'.join(r['name'] for r in valid))
    allrow.update({k:float(np.mean([r[k] for r in valid])) if valid else None for k in ('P','R','AP50','AP5095')})
    return allrow,rows
def unit_tests():
    names=['absent','no_predictions','perfect']
    gt=np.array([[1,1,0,0,.8,.8],[2,1,.1,.1,.3,.3]])
    pr=np.array([[0,.99,0,0,.8,.8],[2,.95,.1,.1,.3,.3]])
    a=prepare({'A':(gt,pr,'A')},3)
    summary,rows=summarize(names,a,allow_missing=True)
    assert rows[0]['AP50'] is None and rows[0]['pred']==1 and rows[0]['gt']==0
    assert rows[1]['gt']==1 and rows[1]['pred']==0 and rows[1]['AP5095']==0 and rows[1]['P']==0
    assert summary['supported']==2 and abs(rows[2]['AP50']-.995)<1e-12 and abs(summary['AP50']-.4975)<1e-12
    try:summarize(names,a)
    except ValueError:pass
    else:raise AssertionError('strict missing-class check')
    a=prepare({'A':(gt[:1],pr[:0],'A')},3)
    assert summarize(names,a,allow_missing=True)[0]['AP50']==0
    return True
if __name__=='__main__':print('metrics unit tests:',unit_tests())
