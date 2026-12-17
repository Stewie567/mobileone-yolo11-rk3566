"""Recheck a low-norm probability map without changing the serialized graph or model."""
import os,sys,csv,json,argparse,hashlib
from pathlib import Path
from record import root,sha,utc
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='2')
def probe(tag,revision='v1',trial=''):
    import cv2,numpy as np,onnx,onnxruntime as ort
    cv2.setNumThreads(1)
    ds=tag.split('_')[0];base=root/'smoke'/trial if trial else root;dest=base/'export'/tag;out=dest/revision
    original=out/(tag+'.report.json')
    info=json.loads(original.read_text(encoding='utf8'))
    assert not (out/'complete.json').exists() and info['tag']==tag and info['epoch']==(1 if trial else 100)
    assert info['checkpoint']==sha(base/'training'/tag/'weights/last.pt')
    g=out/info['onnx']
    def verify():
        assert sha(g)==info['onnx_sha256'] and info['opsets']['ai.onnx']==18
        for f,h in info['external'].items():assert sha(out/f)==h
    verify()
    graph=onnx.load(g)
    onnx.checker.check_model(graph)
    # Only the in-memory diagnostic copy gets three extra outputs.
    original_names=[o.name for o in graph.graph.output]
    assert original_names==list(info['outputs']) and len(original_names)==9
    ops={name:n for n in graph.graph.node for name in n.output}
    for j in [1,4,7]:
        sig=ops[original_names[j]]
        assert sig.op_type=='Sigmoid' and ops[original_names[j+1]].op_type=='Clip'
        logit=sig.input[0]
        graph.graph.output.append(onnx.helper.make_tensor_value_info(logit,onnx.TensorProto.FLOAT,info['outputs'][original_names[j]]))
    opts=ort.SessionOptions();opts.intra_op_num_threads=3;opts.inter_op_num_threads=1
    ref=ort.InferenceSession(str(g),opts,providers=['CPUExecutionProvider'])
    with_logits=ort.InferenceSession(graph.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    samples=list(csv.DictReader((root/'data'/ds/'calibration.csv').open()))[:3]
    review=[];failed=[]
    for i,r in enumerate(samples):
        path=root/'data'/ds/'images/train'/r['image'];assert sha(path)==r['sha256']
        assert info['onnx_check'][i]['image']==r['image']
        bgr=cv2.imread(str(path))
        if bgr.shape[0]!=640:bgr=cv2.resize(bgr,(640,640),interpolation=cv2.INTER_LINEAR)
        batch=np.ascontiguousarray(bgr[:,:,::-1].transpose(2,0,1)[None]).astype(np.float32)/255.
        values={ref.get_inputs()[0].name:batch}
        raw=ref.run(None,values);extra=with_logits.run(None,values)
        assert len(raw)==9 and len(extra)==12 and all(np.array_equal(x,y) for x,y in zip(raw,extra))
        expected=np.load(dest/'reference'/(str(i)+'.npz'))
        reference=[expected['arr_'+str(j)].astype(np.float64) for j in range(9)]
        checks=[]
        for j in range(9):
            a=reference[j];v=raw[j].astype(np.float64)
            assert a.shape==v.shape and np.isfinite(v).all() and np.isfinite(a).all()
            raw_rel=float(np.linalg.norm(v-a)/max(1e-12,np.linalg.norm(a)))
            diff=float(np.abs(v-a).max())
            z=info['onnx_check'][i]['delta'][j]
            assert abs(diff-z['max_abs'])<1e-12 and abs(raw_rel-z['rel_l2'])<1e-10
            b=v
            if j%3:
                logits=extra[9+j//3].astype(np.float64)
                prob=np.exp(-np.logaddexp(0.,-logits))
                b=prob if j%3==1 else np.clip(prob.sum(axis=1,keepdims=True),0.,1.)
            relative=float(np.linalg.norm(b-a)/max(1e-12,np.linalg.norm(a)))
            check=dict(index=j,onnx_rel=raw_rel,abs_max=diff,fp64_sigmoid_rel=relative,reference_max=float(a.max()),runtime_max=float(v.max()))
            if j%3==1:
                mask=a.max(axis=1)>.001
                active=v.max(axis=1)>.001
                check.update(candidates=int(mask.sum()),mask_diff=int((mask!=active).sum()),label_diff=int(((a.argmax(1)!=v.argmax(1))&mask).sum()))
                assert check['mask_diff']==check['label_diff']==0,check
            if raw_rel>=.002:
                assert j%3!=0 and max(a.max(),v.max())<.001 and diff<1e-6,check
                failed.append(dict(sample=i,**check))
            assert relative<.002,check
            checks.append(check)
        review.append(dict(sample=i,sha256=r['sha256'],checks=checks))
    assert len(review)==3 and failed
    verify()
    result=dict(at=utc(),code=sha(__file__),original_report=sha(original),onnx_sha256=sha(g),raw_flagged=failed,all_samples=review,passed=True)
    (out/'numeric_review.json').write_text(json.dumps(result,indent=2)+'\n')
    info.update(numeric_review=sha(out/'numeric_review.json'))
    (out/'complete.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print('REENVALUATED',tag,'unchanged ONNX',sha(g),'flagged',len(failed),'max absolute on flagged',max(x['abs_max'] for x in failed),'max relative after fp64 sigmoid',max(x['fp64_sigmoid_rel'] for x in failed),'mask/label changes 0')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--revision',default='v1');p.add_argument('--trial',default='')
    probe(**vars(p.parse_args()))
