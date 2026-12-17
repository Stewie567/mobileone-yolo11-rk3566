"""Build fresh RKNNs from verified nine-output exports in WSL."""
from pathlib import Path
import os,sys,json,hashlib,time,datetime,shutil,csv,subprocess,traceback
import fcntl,argparse,importlib.metadata as md
root=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,d):
    t=p.with_suffix('.writing');t.write_text(json.dumps(d,indent=2,default=str)+'\n');os.replace(t,p)
def read(p):return json.loads(p.read_text())
def event(d):
    with (root/'logs/conversions.jsonl').open('a') as f:f.write(json.dumps(dict(at=stamp(),**d))+'\n')
def require(x,key):
    if x!=0:raise RuntimeError(f'{key} status {x}')
def stage(dataset,which,number,source):
    import cv2,numpy as np
    cv2.setNumThreads(1)
    recs=list(csv.DictReader((root/'data'/dataset/(which+'.csv')).open()))[:number]
    assert len(recs)==number==len(set(r['sha256'] for r in recs))
    target=source/dataset/which;target.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,r in enumerate(recs):
        assert r['split']==('val' if which=='diagnostic' else 'train')
        p=root/'data'/dataset/'images'/r['split']/r['image']
        assert sha(p)==r['sha256']
        raw=cv2.imread(str(p))
        if raw.shape[:2]!=(640,640): raw=cv2.resize(raw,(640,640),interpolation=cv2.INTER_LINEAR)
        assert raw.shape==(640,640,3) and raw.dtype==np.uint8
        path=target/f'{i:04}.png'
        if not path.exists():assert cv2.imwrite(str(path),raw,[int(cv2.IMWRITE_PNG_COMPRESSION),1])
        assert np.array_equal(cv2.imread(str(path)),raw)
        pix=hashlib.sha256(raw[:,:,::-1].tobytes()).hexdigest()
        rows.append(dict(**r,png_sha256=sha(path),rgb_sha256=pix,path=str(path)))
    assert len({r['rgb_sha256'] for r in rows})==number
    return rows
def child(a,model,local,receipt):
    import onnx
    from rknn.api import RKNN
    from ruamel.yaml import YAML
    mtag,v=model.rsplit('_',1);ds,net=mtag.split('_')
    fp=v=='FP';hybrid=v.startswith('H')
    exp=base/'export'/mtag/a.export
    info=read(exp/'complete.json')
    assert info['epoch']==(1 if a.trial else 100) and info['tag']==mtag and info['opsets']['ai.onnx']==18
    assert sha(base/'training'/mtag/'weights/last.pt')==info['checkpoint']
    assert sha(exp/info['onnx'])==info['onnx_sha256']
    for file,h in info['external'].items():assert sha(exp/file)==h
    assert md.version('rknn-toolkit2')=='2.3.2'
    os.chdir(local)
    for fname in [info['onnx'],*info['external']]:
        dest=local/fname;assert dest.resolve().parent==local.resolve()
        shutil.copyfile(exp/fname,dest);assert sha(dest)==sha(exp/fname)
    graph=onnx.load(info['onnx'],load_external_data=False)
    vis=[[n.name,n.op_type,list(n.input),list(n.output)] for n in graph.graph.node]
    dump(receipt/'topology.json',vis)
    cfg=dict(mean_values=[[0,0,0]],std_values=[[255,255,255]],target_platform='rk3566')
    diag=[];cal=[];dataset=None
    if not fp:
        cfg.update(quantized_dtype='w8a8',quantized_method='channel',quantized_algorithm=('mmse' if v=='MMSE' else 'normal'))
        n=a.samples if a.trial else 500
        cal=stage(ds,'calibration',n,stage_root/'images')
        dataset=local/'dataset.txt'
        dataset.write_text(''.join(r['path']+'\n' for r in cal))
        dump(receipt/'inputs.json',cal)
        shutil.copy2(dataset,receipt/'dataset.txt')
        assert all(sha(p)==r['png_sha256'] for p,r in zip(dataset.read_text().splitlines(),cal))
    if v=='Normal' and ds=='belt' and not a.trial:diag=stage(ds,'diagnostic',35,stage_root/'images')
    if diag:dump(receipt/'diagnostic.json',diag)
    record=dict(model=model,at=stamp(),command=sys.argv,process=os.getpid(),versions={k:md.version(k) for k in ('rknn-toolkit2','numpy','onnx','onnxruntime','torch')},checkpoint=info['checkpoint'],onnx=info['onnx_sha256'],external=info['external'],cfg=cfg,calibration=len(cal),image_hashes_sha256=hashlib.sha256(''.join(x['rgb_sha256'] for x in cal).encode()).hexdigest(),local=str(local),code=sha(__file__))
    dump(receipt/'request.json',record)
    print('CONFIG',record,flush=True)
    r=RKNN(verbose=True)
    try:
        require(r.config(**cfg),'config')
        require(r.load_onnx(model=info['onnx']),'load')
        if hybrid:
            boundary=read(root/'protocol/boundaries.json')['boundaries']
            targets=boundary['MobileOne_Hybrid-'+v[1:]]
            allnodes=boundary['MobileOne_Hybrid-6']
            lookup={k:n for n in graph.graph.node for k in n.output}
            expect=['Conv','Mul','Conv','Relu','Conv','Relu','Conv','Relu','Conv','Relu']
            assert [lookup[k].op_type for k in allnodes]==expect
            assert all(allnodes[i-1] in lookup[k].input for i,k in enumerate(allnodes) if i)
            for i in (2,4,6,8):
                attrs={x.name:onnx.helper.get_attribute_value(x) for x in lookup[allnodes[i]].attribute}
                assert attrs.get('group',1)>1 if i in (2,6) else attrs.get('group',1)==1
            record.update(prefix=targets,topology={n:[lookup[n].op_type,list(lookup[n].input)] for n in allnodes})
            require(r.hybrid_quantization_step1(dataset=str(dataset),proposal=False),'hybrid step1')
            r.release();r=None
            f=local/(mtag+'.quantization.cfg')
            yaml=YAML(); settings=yaml.load(f.read_text())
            assert set(targets)<=set(settings['quantize_parameters']),list(settings['quantize_parameters'])[:20]
            custom=local/(model+'.quantization.cfg')
            first,rest=f.read_bytes().split(b'\n',1)
            assert first.strip()==b'custom_quantize_layers: {}'
            header='custom_quantize_layers:\n'+''.join('    '+n+': float16\n' for n in targets)
            custom.write_bytes(header.encode()+rest)
            # Round-tripping unrelated floats through YAML can alter a low bit.
            assert custom.read_bytes()[len(header):]==rest
            assert yaml.load(custom.read_text())['custom_quantize_layers']=={n:'float16' for n in targets}
            for x in [f,custom,local/(mtag+'.model'),local/(mtag+'.data')]:
                shutil.copyfile(x,receipt/x.name)
            r=RKNN(verbose=True)
            require(r.hybrid_quantization_step2(model_input=str(local/(mtag+'.model')),data_input=str(local/(mtag+'.data')),model_quantization_cfg=str(custom)),'hybrid step2')
        else:
            require(r.build(do_quantization=not fp,dataset=str(dataset) if dataset else None),'build')
        artifact=local/(model+'.rknn')
        require(r.export_rknn(str(artifact)),'export')
        shutil.copyfile(artifact,receipt/artifact.name)
        assert sha(receipt/artifact.name)==sha(artifact)
        record.update(rknn_sha256=sha(artifact),bytes=artifact.stat().st_size,compiled=stamp())
        dump(receipt/'compiled.json',record)
        if diag:
            raw=receipt/'nodes';raw.mkdir(exist_ok=False)
            for i,s in enumerate(diag):
                print('DIAGNOSTIC',i,s['image'],flush=True)
                tmp=local/f'accuracy_analysis_{i:02}'
                require(r.accuracy_analysis(inputs=[s['path']],output_dir=str(tmp)),'accuracy_analysis')
                result=tmp/'error_analysis.txt';assert result.stat().st_size>512
                shutil.copyfile(result,raw/f'{i:02}.txt')
                assert sha(result)==sha(raw/f'{i:02}.txt')
                # Only surplus per-layer tensor dumps from this call. Keep the full numerical report.
                assert tmp.resolve().parent==local.resolve() and tmp.name==f'accuracy_analysis_{i:02}'
                shutil.rmtree(tmp)
        record.update(end=stamp(),diagnostics=len(diag))
        dump(receipt/'complete.json',record)
        print('DONE',model,record['rknn_sha256'],flush=True)
    finally:
        if r:r.release()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='+');p.add_argument('--trial',default='');p.add_argument('--export',default='v1');p.add_argument('--attempt',default='a1');p.add_argument('--samples',type=int,default=8);p.add_argument('--one',action='store_true')
    a=p.parse_args()
    base=root/'smoke'/a.trial if a.trial else root
    stage_root=Path(os.environ.get('RKNN_WORK',str(root/'scratch'))).resolve()/('smoke_'+a.trial if a.trial else 'formal')
    stage_root.mkdir(parents=True,exist_ok=True)
    if not a.one:
        lock=(stage_root.parent/'conversion.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    allowed=read(root/'protocol/frozen.json')['models']
    for model in a.models:
        assert model in allowed
        receipt=base/'quantization'/model/a.attempt
        local=stage_root/model/a.attempt
        if a.one:child(a,model,local,receipt);continue
        if (receipt/'complete.json').exists():
            completed=read(receipt/'complete.json')
            assert completed['rknn_sha256']==sha(receipt/(model+'.rknn')) and completed['onnx']==sha(base/'export'/model.rsplit('_',1)[0]/a.export/(model.rsplit('_',1)[0]+'.onnx'))
            print('VERIFIED DONE',model,flush=True);continue
        receipt.mkdir(parents=True,exist_ok=False)
        local.mkdir(parents=True,exist_ok=False)
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),model,'--export',a.export,'--attempt',a.attempt,'--samples',str(a.samples),'--one']+(['--trial',a.trial] if a.trial else [])
        print(stamp(),'START',model,flush=True)
        with (receipt/'build.log').open('xb') as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1'))
            state=dict(phase=a.trial or 'formal',model=model,cmd=cmd,pid=proc.pid,path=str(receipt),code=sha(__file__),start=stamp())
            event(state);dump(receipt/'process.json',state)
            rc=proc.wait()
        res=dict(**state,end=stamp(),exit=rc,log_sha256=sha(receipt/'build.log'))
        dump(receipt/'exit.json',res);event(res)
        print('EXIT',model,rc,res['end'],flush=True)
        if rc or not (receipt/'complete.json').exists():
            print((receipt/'build.log').read_text(errors='replace')[-1700:]);sys.exit(rc or 1)
