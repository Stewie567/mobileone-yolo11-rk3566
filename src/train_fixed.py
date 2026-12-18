"""One verified training treatment. Use a new process for every treatment."""
import os,sys,json,csv,hashlib,shutil,time,random,platform,subprocess,traceback
from pathlib import Path
import argparse
from record import root,utc,sha
def use_adapter(kind):
    directory=root/'external'/kind
    receipt=json.loads((directory/'source.json').read_text())
    assert receipt['kind']==kind
    for file,h in receipt['sha256'].items():assert sha(directory/file)==h,file
    sys.path.insert(0,str(directory))
    return directory
adapter=use_adapter('train')
os.chdir(root)
os.environ.update(YOLO_CONFIG_DIR=str(root/'training/settings'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',MPLBACKEND='Agg',MKL_NUM_THREADS='4',WANDB_DISABLED='true',WANDB_MODE='disabled',NO_ALBUMENTATIONS_UPDATE='1')
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(exist_ok=True,parents=True)
import torch,cv2,numpy as np,ultralytics,yaml
from ultralytics.models.yolo.detect.train import DetectionTrainer
import ultralytics.data.dataset as yds
from ultralytics.utils import callbacks
cv2.setNumThreads(1)
torch.set_num_threads(4)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
def no_cached_labels(*args,**kwargs):raise FileNotFoundError('scan the current staged labels')
yds.load_dataset_cache_file=no_cached_labels
def dump(p,obj):
    x=p.with_suffix('.writing')
    x.write_text(json.dumps(obj,indent=2,default=str),encoding='utf8')
    os.replace(x,p)
def tensorhash(model):
    h=hashlib.sha256()
    for k,t in model.state_dict().items():
        h.update(k.encode());h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def verify(dataset,tag,smoke):
    stamp=json.loads((root/'protocol/frozen.json').read_text())
    for f,h in stamp['hashes'].items():assert sha(root/f)==h,f
    d=root/'data'/dataset
    assert (d/('smoke.yaml' if smoke else 'data.yaml')).is_file(),'stage data first'
    for x in csv.DictReader((d/('smoke.csv' if smoke else 'manifest.csv')).open()):
        if x['split']=='test':continue
        p=d/'images'/x['split']/x['image']
        assert sha(p)==x['sha256'] and sha(d/'labels'/x['split']/(p.stem+'.txt'))==x['label_sha256'],p
    source=Path(ultralytics.__file__).resolve().parents[1]
    assert source==adapter.resolve() and ultralytics.__version__=='8.4.50'
    return dict(tag=tag,smoke=smoke,batch=stamp['batch'],frozen=sha(root/'protocol/frozen.json'),script=sha(__file__),adapter=sha(source/'source.json'),data_description=sha(d/('smoke.yaml' if smoke else 'data.yaml')),torch=torch.__version__,cuda=torch.version.cuda,python=sys.version,exe=sys.executable,source=str(source),version=ultralytics.__version__,gpu=torch.cuda.get_device_name(0))
from transfer import transfer,need
def trace(t):
    result=[]
    for x in t.transforms:
        record=dict(name=type(x).__name__)
        if hasattr(x,'p'):record['p']=x.p
        if record['name']=='Compose':record['inner']=trace(x)
        if record['name']=='Albumentations':record['active']=x.transform is not None
        result.append(record)
    return result
class Fixed(DetectionTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        model=super().get_model(cfg,weights,verbose)
        if not self.resume and self.tag.startswith("belt_"):
            need(weights is None,'implicit transfer')
            old=torch.random.get_rng_state()
            self.origin=transfer(model,self.tag[-1],True)
            torch.random.set_rng_state(old)
            dump(self.save_dir/'transfer.json',self.origin)
        return model
    def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode='train'):
        workers=self.args.workers
        if mode=='val':self.args.workers=0
        try:return super().get_dataloader(dataset_path,batch_size,rank,mode)
        finally:self.args.workers=workers
    def build_dataset(self,img_path,mode='train',batch=None):
        orig=yds.YOLODataset.build_transforms
        active=(mode=='train' and self.tag.startswith('belt_'))
        def no_aug(s,hyp):
            s.augment=False
            return orig(s,hyp)
        if not active:yds.YOLODataset.build_transforms=no_aug
        try:ds=super().build_dataset(img_path,mode,batch)
        finally:yds.YOLODataset.build_transforms=orig
        tr=trace(ds.transforms)
        names=[x['name'] for x in tr]
        need(bool(ds.augment)==active,'augmentation state')
        if active:
            need('RandomHSV' in names and 'RandomFlip' in names and tr[0]['inner'][0]['name']=='Mosaic' and tr[0]['inner'][0]['p']==self.args.mosaic,'train transforms',tr)
            need(not any(x.get('active') for x in tr),'external augment')
        else:need(names==['LetterBox','Format'],'nonrandom')
        self.loader_stats[mode]=dict(images=len(ds),boxes=sum(len(x['cls']) for x in ds.labels),augment=active,transforms=tr if active else names,files_sha256=hashlib.sha256('\n'.join(Path(x).name for x in ds.im_files).encode()).hexdigest())
        return ds
    def _close_dataloader_mosaic(self):
        super()._close_dataloader_mosaic()
        tr=trace(self.train_loader.dataset.transforms)
        need(tr[0]['inner'][0]['p']==0.,'mosaic still active')
        dump(self.save_dir/'mosaic_closed.json',dict(zero_based_epoch=self.epoch,at=utc(),transforms=tr))
    def final_eval(self):
        print('Fixed endpoint. Leave last.pt intact. No best checkpoint evaluation.',flush=True)
    def save_model(self):
        if self.last.exists():
            prev=self.last.with_name('previous.pt')
            shutil.copyfile(self.last,prev.with_suffix('.tmp'))
            os.replace(prev.with_suffix('.tmp'),prev)
        ok=super().save_model()
        if not ok:raise RuntimeError('nonfinite or failed checkpoint')
        info=dict(epoch=self.epoch+1,epoch0=self.epoch,sha256=sha(self.last),time=utc(),updates=self.ema.updates,batch=self.batch_size,accumulate=self.accumulate,peak_gpu_bytes=torch.cuda.max_memory_allocated(),lr=self.lr,metrics=self.metrics)
        with (self.save_dir/'epochs.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(info,default=float)+'\n')
        dump(self.save_dir/'progress.json',info)
        print('\nSAVED',self.epoch+1,info['sha256'],self.ema.updates,flush=True)
        return True
    def _handle_nan_recovery(self,*args,**kwargs):
        if not torch.isfinite(self.loss).all():raise RuntimeError('nonfinite loss')
        return False
def startup(t):
    assert t.batch_size==t.locked_batch and t.args.patience==0
    assert torch.are_deterministic_algorithms_enabled() and not t.amp
    mods=[m for m in t.model.modules() if m.__class__.__name__=='MobileOneBlock']
    modelinfo=dict(start_utc=utc(),pid=os.getpid(),start_epoch=t.start_epoch,initial_state=tensorhash(t.model),transferred=(t.origin['parameters'] if hasattr(t,'origin') else 0) if not t.resume else 'matched interruption',parameters=sum(p.numel() for p in t.model.parameters()),mobileone_blocks=[dict(inference=bool(m.inference_mode),branches=int(m.num_conv_branches)) for m in mods],dataloaders=t.loader_stats,settings=vars(t.args),deterministic=torch.are_deterministic_algorithms_enabled(),warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),cudnn_deterministic=torch.backends.cudnn.deterministic,tf32=torch.backends.cuda.matmul.allow_tf32)
    if t.tag.startswith('belt_') and not t.resume:
        need(t.origin['parameters']=={'M':1595328,'Y':2546000}[t.tag[-1]],'transfer count')
        need(list(t.model.names.values())==['block','foreign','hole','crack'],'class order')
    if not t.smoke:
        counts=(1489,4988,541,1084) if t.tag.startswith('belt') else (1440,3349,180,430)
        assert tuple(t.loader_stats[m][k] for m in ('train','val') for k in ('images','boxes'))==counts,t.loader_stats
    else:assert all(v['images']==32 for v in t.loader_stats.values())
    dump(t.save_dir/('start.json' if not t.resume else f'restart_{t.start_epoch}.json'),modelinfo)
    (t.save_dir/'model.txt').write_text(str(t.model),encoding='utf8')
    print('MODEL',t.tag,modelinfo['parameters'],modelinfo['mobileone_blocks'],t.save_dir,flush=True)
def check_epoch(t):
    if t.batch_size!=t.locked_batch:raise RuntimeError('unexpected automatic microbatch change')
def run(tag,smoke=False,resume=False,trial='v1',micro=16):
    ds=tag.split('_')[0]; frozen=verify(ds,tag,smoke)
    group=(root/'smoke'/trial/'training') if smoke else root/'training'
    out=group/tag
    params=json.loads((root/'protocol/train.json').read_text())
    if ds=='belt':
        params=json.loads((root/'protocol/PA_training.json').read_text())['train']
        need(micro==16,'PA100 batch')
    if micro!=16:assert (root/'protocol/microbatch_amendment.md').exists() and micro in (8,4,2,1)
    params['batch']=micro
    params.update(model=str(root/'protocol/configs'/(tag+'.yaml')),data=str(root/'data'/ds/('smoke.yaml' if smoke else 'data.yaml')),project=str(group),name=tag,exist_ok=True)
    if smoke:params.update(epochs=1,close_mosaic=0)
    if resume:
        assert frozen==json.loads((out/'identity.json').read_text()),'session mismatch'
        ck=out/'weights/last.pt'
        progress=json.loads((out/'progress.json').read_text())
        assert sha(ck)==progress['sha256'] and progress['epoch']<params['epochs'] and progress['batch']==micro
        assert len(list(csv.DictReader((out/'results.csv').open())))==progress['epoch']
        params['resume']=str(ck)
    else:
        out.mkdir(parents=True,exist_ok=False)
        dump(out/'identity.json',frozen)
    print(frozen,flush=True)
    # No integrations or cloud tracking.
    callbacks.add_integration_callbacks=lambda *a,**k:None
    t=Fixed(overrides=params)
    t.loader_stats={};t.tag=tag;t.smoke=smoke;t.locked_batch=micro
    assert t.save_dir.resolve()==out.resolve(),t.save_dir
    t.add_callback('on_train_start',startup)
    t.add_callback('on_train_epoch_start',check_epoch)
    t.train()
    final=out/'weights/last.pt'
    ck=torch.load(final,map_location='cpu',weights_only=False)
    table=list(csv.DictReader((out/'results.csv').open()))
    logs=[json.loads(line) for line in (out/'epochs.jsonl').read_text().splitlines()]
    assert len(table)==len(logs)==params['epochs']==ck['epoch']+1
    assert [int(row['epoch']) for row in table]==list(range(1,params['epochs']+1))
    assert logs[-1]['sha256']==sha(final) and ck['ema'] is not None
    assert all(torch.isfinite(v).all() for v in ck['ema'].state_dict().values())
    if ds=='belt' and not smoke:
        need(json.loads((out/'mosaic_closed.json').read_text())['zero_based_epoch']==90,'closure')
    done=dict(tag=tag,smoke=smoke,identity=sha(out/'identity.json'),epoch=ck['epoch']+1,end=utc(),last_sha256=sha(final),ema_sha256=tensorhash(ck['ema']),updates=ck['updates'],results_sha256=sha(out/'results.csv'),log_sha256=sha(out/'epochs.jsonl'),classes=ck['ema'].names)
    dump(out/'complete.json',done);print('VERIFIED',done,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag',choices=['belt_M','belt_Y','neu_M','neu_Y']);p.add_argument('--smoke',action='store_true');p.add_argument('--trial',default='v1');p.add_argument('--resume',action='store_true');p.add_argument('--micro',type=int,default=16);run(**vars(p.parse_args()))
