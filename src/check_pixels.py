"""Compare device RGB digests with the measurement lists and, optionally, rebuilt pixels."""
import argparse,csv,hashlib,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def rows(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def need(ok,*why):
    if not ok:raise ValueError(why)
def sha(data):return hashlib.sha256(data).hexdigest()
def verify(file,images=False,device_only=False):
    if images:
        import cv2
        cv2.setNumThreads(1)
    n=0
    def image(dataset,source,expected,before=None):
        nonlocal n
        n+=1
        need(re.fullmatch('[0-9a-f]{64}',expected),'digest',n)
        if not images:return
        path=ROOT/'data'/dataset/'images'/source['split']/source['image']
        need(path.is_file() and sha(path.read_bytes())==source['sha256'],'source image',n)
        raw=cv2.imread(str(path),cv2.IMREAD_COLOR)
        side=640 if dataset=='belt' else 200
        need(raw.shape==(side,side,3),'source dimensions',n)
        rgb=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
        if before is not None:need(sha(rgb)==before,'decoded RGB',n)
        result=cv2.resize(rgb,(640,640),interpolation=cv2.INTER_LINEAR)
        need(sha(result)==expected,'interleaved RGB at 640',n)
    peer=rows(file)
    recorded=rows('records/board/images.csv')
    for dataset,split,count in [('belt','test',222),('neu','test',180),('neu','val',180)]:
        name=dataset+'_'+split
        order=rows('data/'+dataset+'/order_'+split+'.csv')
        scheduled=[r for r in recorded if r['dataset']==dataset and r['split']==split]
        need(len(order)==len(scheduled)==count,'manifest',name)
        for i,(src,obs) in enumerate(zip(order,scheduled)):
            v=peer[n]
            need(src['index']==v['row']==obs['seq']==str(i) and v['source']==name and src['split']==split,'order',i)
            need(src['sha256']==obs['sha256'] and int(v['width'])==(640 if dataset=='belt' else 200),'identity',name,i)
            need(re.fullmatch('[0-9a-f]{64}',v['decoded']) and (dataset!='belt' or v['decoded']==v['prepared']),'decoded image',i)
            image(dataset,src,v['prepared'],v['decoded'])
    need(n==len(peer)==582,'device lists')
    if not device_only:
        c=rows('records/models/calibration_inputs.csv')
        need(len(c)==1000,'calibration length')
        for dataset in ('belt','neu'):
            source=rows('data/'+dataset+'/calibration.csv')
            inputs=[r for r in c if r['dataset']==dataset]
            need(len(inputs)==len(source)==500,'calibration split',dataset)
            for i,(src,obs) in enumerate(zip(source,inputs)):
                need(src['index']==obs['index']==str(i) and src['split']=='train' and src['sha256']==obs['sha256'],'calibration sample',dataset,i)
                image(dataset,src,obs['rgb_sha256'])
        source=rows('data/belt/diagnostic.csv')
        a,b=[rows('records/nodes/belt_'+net+'_Normal_reports.csv') for net in ('M','Y')]
        need(len(a)==len(b)==len(source)==35,'diagnostic length')
        for i,(src,x,y) in enumerate(zip(source,a,b)):
            need(x['sample']==y['sample']==src['index']==str(i) and src['split']=='val','diagnostic order',i)
            need(src['sha256']==x['image_sha256']==y['image_sha256'] and x['pixel_sha256']==y['pixel_sha256'],'diagnostic sample',i)
            image('belt',src,x['pixel_sha256'])
    print('Verified',n,'RGB records'+(' against the reconstructed pixels.' if images else ' against the selection lists.'))
    return n
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--materialized',action='store_true',help='read the images staged by rebuild_data.py')
    p.add_argument('--device',type=Path,default=ROOT/'records/board/rgb_digests.csv')
    p.add_argument('--device-only',action='store_true',help='skip the calibration and operator-diagnostic lists')
    arg=p.parse_args()
    verify(arg.device.resolve(),arg.materialized,arg.device_only)
