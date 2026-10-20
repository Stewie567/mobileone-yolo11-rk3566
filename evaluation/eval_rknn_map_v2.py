import argparse
from pathlib import Path
import numpy as np

IMG_EXTS={".jpg",".jpeg",".png",".bmp"}

def xywh_to_xyxy(v):
    x,y,w,h=v
    return np.array([x-w/2,y-h/2,x+w/2,y+h/2],dtype=float)

def read_gt(p):
    out=[]
    if not p.exists(): return out
    for s in p.read_text(encoding="utf-8").splitlines():
        a=s.split()
        if len(a)>=5:
            out.append((int(float(a[0])),xywh_to_xyxy(list(map(float,a[1:5])))))
    return out

def read_pred(p):
    out=[]
    if not p.exists(): return out
    for s in p.read_text(encoding="utf-8").splitlines():
        a=s.split()
        if len(a)>=6:
            out.append((int(float(a[0])),float(a[1]),
                        xywh_to_xyxy(list(map(float,a[2:6])))))
    return out

def iou(box, boxes):
    if len(boxes)==0: return np.zeros(0)
    x1=np.maximum(box[0],boxes[:,0]); y1=np.maximum(box[1],boxes[:,1])
    x2=np.minimum(box[2],boxes[:,2]); y2=np.minimum(box[3],boxes[:,3])
    inter=np.maximum(0,x2-x1)*np.maximum(0,y2-y1)
    a1=max(0,box[2]-box[0])*max(0,box[3]-box[1])
    a2=np.maximum(0,boxes[:,2]-boxes[:,0])*np.maximum(0,boxes[:,3]-boxes[:,1])
    return inter/np.maximum(a1+a2-inter,1e-12)

def ap101(rec, prec):
    # Versioned correction: no detections must yield zero AP.
    if len(rec) == 0: return 0.0
    mrec=np.concatenate(([0.0],rec,[1.0]))
    mpre=np.concatenate(([1.0],prec,[0.0]))
    mpre=np.flip(np.maximum.accumulate(np.flip(mpre)))
    x=np.linspace(0,1,101)
    return float(np.trapz(np.interp(x,mrec,mpre),x))

def eval_class(data, cls, thr):
    gt_count=0; preds=[]; gtmap={}
    for image_id,r in data.items():
        g=[b for c,b in r["gt"] if c==cls]
        gtmap[image_id]=[np.array(g,dtype=float).reshape(-1,4),np.zeros(len(g),dtype=bool)]
        gt_count += len(g)
        for c,conf,b in r["pred"]:
            if c==cls: preds.append((conf,image_id,b))
    if gt_count==0: return None
    preds.sort(key=lambda x:x[0],reverse=True)
    tp=np.zeros(len(preds)); fp=np.zeros(len(preds))
    for i,(_,image_id,b) in enumerate(preds):
        boxes,matched=gtmap[image_id]
        if len(boxes)==0:
            fp[i]=1; continue
        z=iou(b,boxes); z[matched]=-1
        j=int(np.argmax(z))
        if z[j]>=thr:
            tp[i]=1; matched[j]=True
        else: fp[i]=1
    tp=np.cumsum(tp); fp=np.cumsum(fp)
    rec=tp/max(gt_count,1)
    prec=tp/np.maximum(tp+fp,1e-12)
    ap=ap101(rec,prec)
    if len(rec):
        f1=2*prec*rec/np.maximum(prec+rec,1e-12)
        k=int(np.argmax(f1)); P=float(prec[k]); R=float(rec[k])
    else: P=R=0.0
    return ap,P,R,gt_count,len(preds)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--images",required=True)
    p.add_argument("--labels",required=True)
    p.add_argument("--preds",required=True)
    p.add_argument("--num-classes",type=int,default=7)
    a=p.parse_args()

    images=sorted(x for x in Path(a.images).iterdir()
                  if x.is_file() and x.suffix.lower() in IMG_EXTS)
    data={}
    missing=0
    for img in images:
        s=img.stem
        pp=Path(a.preds)/(s+".txt")
        if not pp.exists(): missing+=1
        data[s]={"gt":read_gt(Path(a.labels)/(s+".txt")),
                 "pred":read_pred(pp)}

    print("images:",len(images))
    print("missing prediction txt:",missing)

    thrs=np.arange(0.50,0.96,0.05)
    aps=np.full((a.num_classes,len(thrs)),np.nan)
    Ps=np.full(a.num_classes,np.nan); Rs=np.full(a.num_classes,np.nan)

    print("\nclass      GT    Pred       P       R    AP50   AP50-95")
    print("-"*62)
    for c in range(a.num_classes):
        base=None
        for j,t in enumerate(thrs):
            r=eval_class(data,c,float(t))
            if r is None: continue
            aps[c,j]=r[0]
            if j==0:
                base=r; Ps[c]=r[1]; Rs[c]=r[2]
        if base is None:
            print(f"{c:<6}      0       0       -       -       -         -")
        else:
            print(f"{c:<6}{base[3]:>7}{base[4]:>8}{Ps[c]:>8.4f}{Rs[c]:>8.4f}"
                  f"{aps[c,0]:>8.4f}{np.nanmean(aps[c]):>10.4f}")

    valid=~np.all(np.isnan(aps),axis=1)
    print("\nOverall")
    print("Precision     :",float(np.nanmean(Ps[valid])))
    print("Recall        :",float(np.nanmean(Rs[valid])))
    print("mAP@0.50      :",float(np.nanmean(aps[valid,0])))
    print("mAP@0.50:0.95 :",float(np.nanmean(aps[valid])))

if __name__=="__main__":
    main()
