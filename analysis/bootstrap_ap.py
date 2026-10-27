"""Paired conditional AP bootstrap, preserving historical-v1 metric semantics."""
import argparse, csv, hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT/'evaluation/eval_rknn_map.py'
spec = importlib.util.spec_from_file_location('historical', EV)
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
MODEL_ORDER = ['YOLO11n-Normal','YOLO11n-MMSE','MobileOne-Normal','MobileOne-MMSE','Hybrid-6']
PAIRS = [(1,0,'YOLO11n MMSE-Normal'), (3,2,'MobileOne MMSE-Normal'), (4,3,'MobileOne H6-MMSE')]
THRS = np.arange(.5,.96,.05)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def cache_image(record, cls):
    boxes=np.array([b for c,b in record['gt'] if c==cls]).reshape(-1,4)
    preds=sorted([(s,b) for c,s,b in record['pred'] if c==cls], key=lambda p:p[0], reverse=True)
    tp=np.zeros((len(preds),10),dtype=np.float64)
    overlaps=[ev.iou(b,boxes) for s,b in preds]
    for j,t in enumerate(THRS):
        matched=np.zeros(len(boxes),dtype=bool)
        for k,z0 in enumerate(overlaps):
            if not len(boxes): continue
            z=z0.copy(); z[matched]=-1; g=int(np.argmax(z))
            if z[g]>=t: tp[k,j]=1; matched[g]=True
    return len(boxes),np.array([s for s,b in preds]),tp

def evaluate_cached(caches, ids):
    aps=[]
    for c in range(4):
        entries=[caches[i][c] for i in ids]
        gt=sum(x[0] for x in entries)
        if not gt: aps.append(np.full(10,np.nan)); continue
        conf=np.concatenate([x[1] for x in entries])
        tp=np.concatenate([x[2] for x in entries],axis=0)
        tp=tp[np.argsort(-conf,kind='stable')]
        ctp=np.cumsum(tp,axis=0)
        rec=ctp/gt; prec=ctp/np.arange(1,len(tp)+1)[:,None]
        aps.append(np.array([ev.ap101(rec[:,j],prec[:,j]) for j in range(10)]))
    aps=np.array(aps)
    return np.array([np.nanmean(aps[:,0]),np.nanmean(aps)])

def evaluate_reference(records, ids):
    data={str(k):records[i] for k,i in enumerate(ids)}
    ap=np.array([[np.nan if (r:=ev.eval_class(data,c,float(t))) is None else r[0] for t in THRS] for c in range(4)])
    return np.array([np.nanmean(ap[:,0]),np.nanmean(ap)])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,required=True)
    parser.add_argument('--predictions',type=Path,required=True,help='JSON mapping the five paper IDs to prediction directories; relative paths resolve against this JSON')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--verify-only',action='store_true',help='Check full and duplicate samples without running 4000 resamples')
    args=parser.parse_args()
    DATA=args.dataset_root
    predmap=json.loads(args.predictions.read_text(encoding='utf-8'))
    if set(predmap)!=set(MODEL_ORDER):raise ValueError('Expected exactly '+str(MODEL_ORDER))
    MODELS={k:(args.predictions.resolve().parent/Path(predmap[k])).resolve() for k in MODEL_ORDER}
    out=args.output_dir; out.mkdir(parents=True,exist_ok=False)
    images=sorted(p for p in (DATA/'images/val').iterdir() if p.suffix.lower() in ev.IMG_EXTS)
    assert len(images)==234
    groups={}
    for i,p in enumerate(images): groups.setdefault(p.stem.split('.rf.')[0],[]).append(i)
    assert len(groups)==213
    table={r['config_id']:r for r in csv.DictReader((ROOT/'examples/results/Main_12_Configurations.csv').open(encoding='utf-8-sig'))}
    allc=[]; allrecords=[]; point=[]; checks=[]; manifest=[]
    rng=np.random.default_rng(1701)
    for name,pred in MODELS.items():
        assert {p.stem for p in pred.glob('*.txt')}=={p.stem for p in images}
        records=[]
        for p in images:
            label=DATA/'labels/val'/(p.stem+'.txt'); pp=pred/(p.stem+'.txt')
            if not label.is_file() or not pp.is_file():raise FileNotFoundError(label if not label.is_file() else pp)
            gt=ev.read_gt(label); det=ev.read_pred(pp)
            assert all(0<=c<4 and np.isfinite(b).all() for c,b in gt)
            assert all(0<=c<4 and 0<=s<=1 and np.isfinite(b).all() for c,s,b in det)
            records.append({'gt':gt,'pred':det})
            manifest.append({'model':name,'image':p.name,'image_sha256':sha(p),'label_sha256':sha(label),'prediction_path':str(pp),'prediction_sha256':sha(pp)})
        caches=[[cache_image(r,c) for c in range(4)] for r in records]
        ids=np.arange(234); fast=evaluate_cached(caches,ids); reference=evaluate_reference(records,ids)
        expected=np.array([float(table[name]['AP50']),float(table[name]['AP50_95'])])
        np.testing.assert_allclose(fast,reference,atol=1e-12,rtol=0)
        np.testing.assert_allclose(fast,expected,atol=1e-12,rtol=0)
        duplicate_errors=[]
        for z in range(2):
            sample=np.r_[rng.integers(0,234,12),[0,0,1,1]]
            a=evaluate_cached(caches,sample); b=evaluate_reference(records,sample)
            np.testing.assert_allclose(a,b,atol=1e-12,rtol=0); duplicate_errors.append(float(np.max(abs(a-b))))
        checks.append({'model':name,'cached':fast.tolist(),'reference':reference.tolist(),'historical':expected.tolist(),'duplicate_sample_errors':duplicate_errors})
        print('VERIFIED',name,fast.tolist(),flush=True)
        allc.append(caches); allrecords.append(records); point.append(fast)
    point=np.array(point)
    (out/'verification.json').write_text(json.dumps({'numpy':np.__version__,'evaluator_sha256':sha(EV),'checks':checks,'image_count':234,'source_proxy_groups':213,'gt_count':sum(len(r['gt']) for r in allrecords[0])},indent=2),encoding='utf-8')
    (out/'input_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    if args.verify_only:
        print('REFERENCE_VERIFICATION_COMPLETE',flush=True); return
    results=[]
    for method,seed,units in [('source_group',20261026,list(groups.values())),('image',20261027,[[i] for i in range(234)])]:
        rng=np.random.default_rng(seed); draws=rng.integers(0,len(units),size=(2000,len(units)),dtype=np.int32)
        np.save(out/f'{method}_draws.npy',draws)
        values=np.empty((2000,len(MODELS),2)); start=time.time()
        for b,draw in enumerate(draws):
            # Canonical source-image order fixes confidence-tie ordering across resamples.
            ids=np.sort(np.concatenate([units[j] for j in draw]))
            for m,caches in enumerate(allc): values[b,m]=evaluate_cached(caches,ids)
            if (b+1)%100==0: print(method,b+1,'elapsed_s',round(time.time()-start,1),flush=True)
        np.save(out/f'{method}_model_metrics.npy',values)
        with (out/f'{method}_paired_differences.csv').open('x',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['replicate','pair','delta_AP50','delta_AP50_95'])
            for b in range(2000):
                for a,c,label in PAIRS: w.writerow([b+1,label,*(values[b,a]-values[b,c])])
        for a,c,label in PAIRS:
            delta=values[:,a]-values[:,c]
            ci=np.quantile(delta,[.025,.975],axis=0); ci1000=np.quantile(delta[:1000],[.025,.975],axis=0)
            results.append({'method':method,'seed':seed,'replicates':2000,'pair':label,'point_difference':(point[a]-point[c]).tolist(),'ci95_low':ci[0].tolist(),'ci95_high':ci[1].tolist(),'ci1000_low':ci1000[0].tolist(),'ci1000_high':ci1000[1].tolist(),'endpoint_change_max':float(np.max(abs(ci-ci1000)))})
        (out/f'{method}_summary.json').write_text(json.dumps(results[-3:],indent=2),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps({'metric_order':['AP50','AP50:95'],'model_order':list(MODELS),'point_metrics':point.tolist(),'comparisons':results},indent=2),encoding='utf-8')
    print('BOOTSTRAP_COMPLETE',flush=True)

if __name__=='__main__': main()
