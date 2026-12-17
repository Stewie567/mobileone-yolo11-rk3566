from record import root,sha,utc
from pathlib import Path
import json,csv,tarfile,sys,io
args=sys.argv[1:];testmode='--smoke' in args
if '--probe-images' in args:
    assert args==['--probe-images']
    testmode=True
base=root/'smoke/v1' if testmode else root
dest='smoke/v1/' if testmode else ''
out=base/'board';out.mkdir(parents=True,exist_ok=True)
name='smoke_pack' if testmode else 'image_pack'
if '--probe-images' in args:name='probe_images'
if '--models' in args:name='models_'+args[-1]
files={};textfiles={}
if '--models' not in args:
    for ds in ('belt','neu'):
        for s in (['train'] if testmode else (['test'] if ds=='belt' else ['val','test'])):
            d=root/'data'/ds
            rows=list(csv.DictReader((d/('smoke.csv' if testmode else 'order_'+s+'.csv')).open()))
            if testmode:rows=rows[:8]
            assert len(rows)==len({r['image'] for r in rows})
            for r in rows:
                assert r['split']==s
                p=d/'images'/s/r['image']
                assert sha(p)==r['sha256'] and p.name==r['image']
                files[dest+'data/'+ds+'_'+s+'/'+p.name]=p
            textfiles[dest+'data/'+ds+'_'+s+'/order.txt']=''.join(r['image']+'\n' for r in rows).encode()
if testmode and '--probe-images' not in args or '--models' in args:
    mlist=['belt_M_H6','belt_Y_FP','neu_M_Normal','neu_Y_Normal'] if testmode else args[1:-1]
    for model in mlist:
        f=base/'quantization'/model/('a1' if testmode else args[-1])
        info=json.loads((f/'complete.json').read_text())
        p=f/(model+'.rknn');assert sha(p)==info['rknn_sha256'] and info['model']==model
        files[dest+'models/'+p.name]=p
import hashlib
hashes={k:sha(f) for k,f in files.items()}
hashes.update({k:hashlib.sha256(v).hexdigest() for k,v in textfiles.items()})
textfiles[dest+name+'.sha256']=''.join(f'{h}  {k}\n' for k,h in hashes.items()).encode()
with tarfile.open(out/(name+'.tar'),'x') as tar:
    for k,p in files.items():tar.add(p,arcname=k,recursive=False)
    for k,b in textfiles.items():
        item=tarfile.TarInfo(k);item.size=len(b);tar.addfile(item,io.BytesIO(b))
print(utc(),name,len(files),sha(out/(name+'.tar')))
