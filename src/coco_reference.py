"""Use the official pycocotools bbox evaluator with standard 100 maximum detections."""
import io,contextlib,sys,math
from pathlib import Path
import numpy as np
def coco_reference(names,data,side,return_ranks=False):
    vendor=Path(__file__).resolve().parents[1]/'analysis/vendor'
    if vendor.exists():sys.path.insert(0,str(vendor))
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    images=[];cats=[dict(id=i+1,name=c) for i,c in enumerate(names)]
    annotations=[];detections=[]
    for k,key in enumerate(sorted(data),1):
        images.append(dict(id=k,width=side,height=side))
        gt,pred,_=data[key]
        for arr,out in ((gt,annotations),(pred,detections)):
            for c,score,l,t,r,b in arr:
                w,h=(r-l)*side,(b-t)*side
                row=dict(image_id=k,id=len(out)+1,category_id=int(c)+1,bbox=[l*side,t*side,w,h],area=w*h,iscrowd=0)
                if out is detections:row['score']=float(score)
                out.append(row)
    with contextlib.redirect_stdout(io.StringIO()):
        g=COCO();g.dataset=dict(images=images,categories=cats,annotations=annotations);g.createIndex()
        d=COCO();d.dataset=dict(images=images,categories=cats,annotations=detections);d.createIndex()
        e=COCOeval(g,d,'bbox')
        e.evaluate();e.accumulate();e.summarize()
    assert e.params.maxDets==[1,10,100]
    p=e.eval['precision'][:,:,:,0,2]
    def valid(a):return float(a[a>=0].mean()) if (a>=0).any() else None
    overall=dict(coco_AP50=valid(p[0]),coco_AP5095=valid(p))
    if overall['coco_AP50'] is not None:
        assert abs(overall['coco_AP50']-float(e.stats[1]))<1e-12
        assert abs(overall['coco_AP5095']-float(e.stats[0]))<1e-12
    byclass=[dict(coco_AP50=valid(p[0,:,c]),coco_AP5095=valid(p[:,:,c])) for c in range(len(names))]
    if not return_ranks:return overall,byclass
    ranks=[]
    for i in range(len(names)):
        sets=[a for a in e.evalImgs if a and a['aRng']==e.params.areaRng[0] and a['category_id']==i+1]
        conf=np.array([x for a in sets for x in a['dtScores']])
        order=np.argsort(-conf,kind='stable')
        assert all(not a['dtIgnore'].any() and not a['gtIgnore'].any() for a in sets)
        tp=np.hstack([a['dtMatches']!=0 for a in sets])[:,order] if sets else np.zeros((10,0),bool)
        ranks.append((len(conf),[list((np.flatnonzero(q)+1).tolist()) for q in tp]))
    return overall,byclass,ranks
if __name__=='__main__':
    z=np.empty((0,6)); g=np.array([[0,1,.1,.1,.6,.7]])
    for preds,expect in [(g,1),(z,0)]:
        s,c=coco_reference(['target','unsupported'],{'sample':(g,preds,0)},640)
        assert c[1]['coco_AP50'] is None and abs(s['coco_AP5095']-expect)<1e-12
    print('COCO checks passed')
