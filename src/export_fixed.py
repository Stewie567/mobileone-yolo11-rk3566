"""Make independent PyTorch head references and verify a Rockchip export."""
import os,sys,json,csv,argparse,shutil,hashlib,contextlib
from pathlib import Path
from record import root,sha,utc
p=argparse.ArgumentParser()
p.add_argument('tag');p.add_argument('action',choices=['ref','export']);p.add_argument('--trial',default='');p.add_argument('--revision',default='v1');p.add_argument('--project',type=Path,default=root/'external/export');p.add_argument('--trace',action='store_true')
a=p.parse_args();tag=a.tag;ds=tag.split('_')[0]
base=root/'smoke'/a.trial if a.trial else root
run=base/'training'/tag
dest=base/'export'/tag
ref=dest/'reference'
out=dest/a.revision
os.environ.update(YOLO_CONFIG_DIR=str(base/'export'/'settings'),YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',NO_ALBUMENTATIONS_UPDATE='1',MKL_NUM_THREADS='3',OMP_NUM_THREADS='3')
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(exist_ok=True,parents=True)
ck=run/'weights/last.pt'; info=json.loads((run/'complete.json').read_text())
assert sha(ck)==info['last_sha256'] and info['epoch']==(1 if a.trial else 100) and bool(a.trial)==info['smoke']
assert sha(run/'results.csv')==info['results_sha256'] and sha(run/'epochs.jsonl')==info['log_sha256']
assert [int(r['epoch']) for r in csv.DictReader((run/'results.csv').open())]==list(range(1,info['epoch']+1))
assert json.loads((run/'epochs.jsonl').read_text().splitlines()[-1])['sha256']==sha(ck)
def use_adapter(kind):
    directory=root/'external'/kind
    receipt=json.loads((directory/'source.json').read_text())
    assert receipt['kind']==kind
    for file,h in receipt['sha256'].items():assert sha(directory/file)==h,file
    sys.path.insert(0,str(directory))
    return directory
adapter=use_adapter('export' if a.action=='export' else 'train')
import cv2,torch,numpy as np,ultralytics
torch.set_num_threads(3);cv2.setNumThreads(1)
if a.action=='export':
    assert a.project.resolve() in Path(ultralytics.__file__).resolve().parents
    assert adapter.resolve()==a.project.resolve() and ultralytics.__version__=='8.3.9'
def dump(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def samples():
    for i,r in enumerate(list(csv.DictReader((root/'data'/ds/'calibration.csv').open()))[:3]):
        path=root/'data'/ds/'images'/'train'/r['image'];assert sha(path)==r['sha256']
        img=cv2.imread(str(path))
        if img.shape[0]!=640:img=cv2.resize(img,(640,640),interpolation=cv2.INTER_LINEAR)
        yield i, np.ascontiguousarray(img[:,:,::-1].transpose(2,0,1)[None]).astype(np.float32)/255.,r['image']
def inputs(mod):
    cap={}
    def hook(k):
        def save(m,ii,oo):
            cap[k]=oo.detach().cpu().clone()
        return save
    hd=mod.model[-1]
    hooks=[x.register_forward_hook(hook((j,i))) for j,g in enumerate([hd.cv2,hd.cv3]) for i,x in enumerate(g)]
    with torch.no_grad():
        for i,img,im in samples():
            cap.clear()
            y=mod(torch.from_numpy(img))
            vals=[]
            for j in range(3):
                prob=cap[1,j].sigmoid()
                vals.extend([cap[0,j].numpy(),prob.numpy(),prob.sum(1,keepdim=True).clamp(0,1).numpy()])
            yield i,vals,im
    for h in hooks:h.remove()
def compare(refs,results):
    stats=[]
    assert len(refs)==len(results)==9
    for x,y in zip(refs,results):
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        err=np.abs(x.astype(float)-y.astype(float))
        stats.append(dict(max_abs=float(err.max()),mean_abs=float(err.mean()),rel_l2=float(np.linalg.norm(err)/max(1e-12,np.linalg.norm(x.astype(float)))),size=x.size))
    return stats
def loadref(i):return [np.load(ref/(str(i)+'.npz'))['arr_'+str(j)] for j in range(9)]
environment=dict(at=utc(),python=sys.version,torch=torch.__version__,ultralytics=ultralytics.__version__,code=sha(__file__),source=ultralytics.__file__,tag=tag,epoch=info['epoch'],checkpoint=sha(ck),classes=info['classes'])
nc=len(info['classes'])
if a.action=='ref':
    ref.mkdir(exist_ok=False,parents=True)
    data=torch.load(ck,map_location='cpu',weights_only=False)
    assert data['epoch']==info['epoch']-1
    model=data['ema'].float().eval()
    if ds=='belt' and 'source_names' in info:
        assert list(model.names.values())==info['source_names']
        assert list(info['classes'].values())==['block','foreign','hole','crack']
        model.names={int(k):v for k,v in info['classes'].items()}
    assert list(model.names.values())==list(info['classes'].values())
    for i,vals,im in inputs(model):
        np.savez(ref/(str(i)+'.npz'),*vals)
    blocks=[m for m in model.modules() if type(m).__name__=='MobileOneBlock']
    before=[bool(m.inference_mode) for m in blocks]
    for m in blocks:m.reparameterize()
    assert all(m.inference_mode for m in blocks)
    checks=[dict(image=im,delta=compare(loadref(i),v)) for i,v,im in inputs(model)]
    environment.update(mobileone_blocks=len(blocks),already_single=sum(before),folded=len(blocks)-sum(before),fold_check=checks)
    dump(ref/'reference.json',environment)
    print('PyTorch MobileOne folded',len(blocks)-sum(before),'max_abs',max(t['max_abs'] for c in checks for t in c['delta']))
    assert max(t['rel_l2'] for c in checks for t in c['delta'])<.001
else:
    import onnx,onnxruntime as ort
    from ultralytics import YOLO
    out.mkdir(parents=True,exist_ok=False)
    assert json.loads((ref/'reference.json').read_text())['checkpoint']==sha(ck)
    w=out/(tag+'.pt')
    # Only this job's new, verified local checkpoint is deserialized.
    data=torch.load(ck,map_location='cpu',weights_only=False)
    assert data['epoch']==info['epoch']-1
    mod=data['ema'].float().eval()
    if ds=='belt' and 'source_names' in info:
        assert list(mod.names.values())==info['source_names']
        assert list(info['classes'].values())==['block','foreign','hole','crack']
        mod.names={int(k):v for k,v in info['classes'].items()}
    mod.model[-1].end2end=False
    mod.model[-1].export=False
    checks=[dict(image=im,delta=compare(loadref(i),v)) for i,v,im in inputs(mod)]
    print('Exporter model vs PyTorch max_abs',max(t['max_abs'] for c in checks for t in c['delta']))
    assert max(t['rel_l2'] for c in checks for t in c['delta'])<.001
    torch.save(dict(model=mod,epoch=data['epoch'],train_args=data['train_args']),w)
    # The upstream exporter hard-codes opset 12 even when its public parameter is 18.
    # Keep the exporter, head and fusion unchanged. Adapt only this in-process export call.
    orig_export=torch.onnx.export
    def fixed(model,args,f,*rest,**kwargs):
        assert int(kwargs['opset_version']) in (12,18)
        kwargs.update(opset_version=18,dynamo=not a.trace)
        print('torch.onnx.export',kwargs,flush=True)
        return orig_export(model,args,f,*rest,**kwargs)
    torch.onnx.export=fixed
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    y=YOLO(str(w),task='detect')
    g=Path(y.export(format='rknn',imgsz=640,batch=1,dynamic=False,half=False,opset=18,device='cpu',simplify=False)).resolve()
    assert g.parent==out and g.suffix=='.onnx'
    onnx.checker.check_model(str(g))
    graph=onnx.load(g,load_external_data=False)
    versions={x.domain or 'ai.onnx':x.version for x in graph.opset_import}
    assert versions['ai.onnx']==18
    ext={kv.value for t in graph.graph.initializer for kv in t.external_data if kv.key=='location'}
    external={k:sha(g.parent/k) for k in ext}
    opts=ort.SessionOptions();opts.intra_op_num_threads=3;opts.inter_op_num_threads=1
    sess=ort.InferenceSession(str(g),sess_options=opts,providers=['CPUExecutionProvider'])
    assert len(sess.get_inputs())==1 and sess.get_inputs()[0].shape==[1,3,640,640]
    outs={o.name:o.shape for o in sess.get_outputs()}
    assert list(outs.values())==[[1,k,s,s] for s in (80,40,20) for k in (64,nc,1)],outs
    tested=[]
    for i,img,im in samples():
        v=sess.run(None,{sess.get_inputs()[0].name:img})
        tested.append(dict(image=im,delta=compare(loadref(i),v)))
    environment.update(exporter=sha(a.project/'ultralytics/engine/exporter.py'),dynamo=not a.trace,export_input=sha(w),onnx=g.name,onnx_sha256=sha(g),external=external,opsets=versions,outputs=outs,compatibility=checks,onnx_check=tested,first_nodes=[[x.op_type,x.name,list(x.output)] for x in graph.graph.node[:30]])
    dump(g.with_suffix('.report.json'),environment)
    print('ONNX',outs,'opsets',versions,'max_abs',max(t['max_abs'] for c in tested for t in c['delta']),'max relative L2',max(t['rel_l2'] for c in tested for t in c['delta']))
    if max(t['rel_l2'] for c in tested for t in c['delta'])>=.002:
        from recheck_onnx import probe
        probe(tag,a.revision,a.trial)
    else:dump(out/'complete.json',environment)
