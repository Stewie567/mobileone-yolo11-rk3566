"""Checkpoint-level CPU reference for deployment and precision checks."""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
from record import root,sha,utc

def use_adapter(kind):
    directory=root/'external'/kind
    receipt=json.loads((directory/'source.json').read_text())
    assert receipt['kind']==kind
    for file,h in receipt['sha256'].items():assert sha(directory/file)==h,file
    sys.path.insert(0,str(directory))
    return directory

def decode(y,side,nc):
    import numpy as np
    assert y.shape==(1,4+nc,8400) and np.isfinite(y).all()
    logits=y[0].T
    labels=logits[:,4:].argmax(1)
    scores=logits[:,4:].max(1)
    select=np.flatnonzero(scores>np.float32(.001))
    select=select[np.argsort(-scores[select],kind='stable')]
    scores=scores[select]
    label=labels[select]
    xy=logits[select,:2]
    half=logits[select,2:4]*.5
    boxes=np.column_stack([xy-half,xy+half])
    pixels=(np.clip(boxes,0,640)*np.float32(side)/np.float32(640)).astype(int)
    area=np.prod(boxes[:,2:]-boxes[:,:2]+1,axis=1)
    remain=np.flatnonzero((pixels[:,2:]>pixels[:,:2]).all(1))
    lines=[]
    while len(remain):
        i=remain[0]
        c=label[i];x1,y1,x2,y2=pixels[i]
        lines.append(f'{c} {scores[i]:.8f} {(x1+x2)/(2*side):.8f} {(y1+y2)/(2*side):.8f} {(x2-x1)/side:.8f} {(y2-y1)/side:.8f}\n')
        if len(lines)==128:break
        remain=remain[1:]
        width=np.maximum(0,np.minimum(boxes[i,2:],boxes[remain,2:])-np.maximum(boxes[i,:2],boxes[remain,:2])+1)
        inter=width.prod(1)
        remain=remain[(label[remain]!=c)|(inter/(area[i]+area[remain]-inter)<=np.float32(.45))]
    return ''.join(lines)

def reference(tag,trial='',splits=None):
    ds=tag.split('_')[0]
    base=root/'smoke'/trial if trial else root
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',YOLO_CONFIG_DIR=str(base/'export/settings'),YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',NO_ALBUMENTATIONS_UPDATE='1',MKL_NUM_THREADS='3',OMP_NUM_THREADS='3')
    Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True,exist_ok=True)
    adapter=use_adapter('train')
    import torch,cv2,numpy as np,ultralytics
    assert adapter.resolve() in Path(ultralytics.__file__).resolve().parents
    from metrics import load_split,prepare,summarize
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    assert not torch.cuda.is_available()
    d=root/'data'/ds
    run=base/'training'/tag
    out=base/'analysis/cpu'/tag
    ck=run/'weights/last.pt'
    info=json.loads((run/'complete.json').read_text())
    assert info['tag']==tag and sha(ck)==info['last_sha256'] and info['epoch']==(1 if trial else 100) and bool(trial)==info['smoke']
    assert sha(run/'results.csv')==info['results_sha256'] and sha(run/'epochs.jsonl')==info['log_sha256']
    assert [int(r['epoch']) for r in csv.DictReader((run/'results.csv').open())]==list(range(1,info['epoch']+1))
    assert json.loads((run/'epochs.jsonl').read_text().splitlines()[-1])['sha256']==sha(ck)
    cp=torch.load(ck,map_location='cpu',weights_only=False)
    assert cp['epoch']==info['epoch']-1
    model=cp['ema'].float().eval()
    if ds=='belt' and 'source_names' in info:
        assert list(model.names.values())==info['source_names']
        assert list(info['classes'].values())==['block','foreign','hole','crack']
        model.names={int(k):v for k,v in info['classes'].items()}
    classes=json.loads((d/'audit.json').read_text())['names']
    assert list(model.names.values())==list(info['classes'].values())==classes
    meta=dict(tag=tag,version=ultralytics.__version__,torch=torch.__version__,opencv=cv2.__version__,device='cpu',epoch=info['epoch'],checkpoint=sha(ck),code=sha(__file__),manifest=sha(d/'manifest.csv'),trial=trial)
    for split in (['train'] if trial else splits or ['test','val']):
        dest=out/split
        rows=[r for r in csv.DictReader((d/'manifest.csv').open()) if r['split']==split]
        if trial:rows=rows[:8]
        if (dest/'complete.json').exists():
            old=json.loads((dest/'complete.json').read_text())
            assert all(old[k]==v for k,v in meta.items()) and old['split']==split
            assert {s.name:sha(s) for s in (dest/'predictions').glob('*.txt')}==old['hashes']
            print('verified existing',tag,split)
            continue
        pred=dest/'predictions';pred.mkdir(parents=True,exist_ok=False)
        start=utc()
        with torch.inference_mode():
            for j,r in enumerate(rows):
                path=d/'images'/split/r['image']
                assert sha(path)==r['sha256']
                bgr=cv2.imread(str(path))
                side=int(r['width']);assert bgr.shape==(side,side,3)
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                if side!=640:rgb=cv2.resize(rgb,(640,640),interpolation=cv2.INTER_LINEAR)
                x=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float().unsqueeze(0).div_(255)
                out0=model(x)
                y=out0[0] if isinstance(out0,tuple) else out0
                s=decode(y.cpu().numpy(),side,len(classes))
                (pred/(path.stem+'.txt')).write_bytes(s.encode())
                if j%50==0:print(tag,split,j+1,len(rows),utc(),flush=True)
        names,data=load_split(root,ds,split,pred,subset=[r['image'] for r in rows])
        macro,byclass=summarize(names,prepare(data,len(names)),allow_missing=bool(trial or (ds=='belt' and split=='val')))
        result=dict(**meta,split=split,start=start,end=utc(),hashes={p.name:sha(p) for p in sorted(pred.glob('*.txt'))},macro=macro,per_class=byclass)
        (dest/'complete.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print('CPU REFERENCE',tag,split,macro,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--trial',default='')
    p.add_argument('--splits',choices=['test','val'],nargs='+')
    a=p.parse_args()
    for tag in a.tags:reference(tag,a.trial,a.splits)
