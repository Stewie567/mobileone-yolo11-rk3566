"""Prepare a model subset and a signed-by-digest execution inventory for this machine."""
import sys,hashlib,tarfile,io,json,os,csv
from pathlib import Path
from record import root,sha,utc
board=root/'board'
batch=sys.argv[1]
models=sys.argv[2:]
assert batch.isalnum() and models
frozen=json.loads((root/'protocol/frozen.json').read_text())
pack=board/'image_pack.tar'
with tarfile.open(pack) as tar:
    def checkfile(k):return hashlib.sha256(tar.extractfile(k).read()).hexdigest()
    entries={s:checkfile('data/'+s+'/order.txt') for s in ('belt_test','neu_test','neu_val')}
    packsha=checkfile('image_pack.sha256')
bin_id=(board/'binary.sha256').read_text().split()[0]
assert len(bin_id)==64 and all(c in '0123456789abcdef' for c in bin_id)
cfg=dict(matrix_sha256=sha(root/'protocol/matrix.csv'),binary_sha256=bin_id,pack_sha256=packsha,orders=entries,models={})
assert cfg['matrix_sha256']==frozen['hashes']['protocol/matrix.csv']
files={}
for model in frozen['models']:
    ready=sorted((root/'quantization'/model).glob('*/complete.json'))
    if not ready:
        assert model not in models,'missing '+model
        continue
    record=json.loads(ready[-1].read_text())
    t=model.rsplit('_',1)[0]
    assert sha(root/'training'/t/'weights/last.pt')==record['checkpoint']
    assert sha(root/'export'/t/'v1'/(t+'.onnx'))==record['onnx']
    assert record['model']==model and record['calibration']==(0 if model.endswith('_FP') else 500)
    src=ready[-1].parent/(model+'.rknn')
    assert sha(src)==record['rknn_sha256']
    cfg['models'][model]=record['rknn_sha256']
    if model in models:files[model]=src
assert set(files)==set(models)
cfgbytes=(json.dumps(cfg,indent=2)+'\n').encode()
name=board/(batch+'.tar')
with tarfile.open(name,'x') as tar:
    for k,v in files.items():tar.add(v,arcname='models/'+k+'.rknn',recursive=False)
    data=tarfile.TarInfo(batch+'.json');data.size=len(cfgbytes);tar.addfile(data,io.BytesIO(cfgbytes))
(board/(batch+'.json')).write_bytes(cfgbytes)
print('BUNDLE',batch,len(files),name.stat().st_size,sha(name),hashlib.sha256(cfgbytes).hexdigest(),utc())
