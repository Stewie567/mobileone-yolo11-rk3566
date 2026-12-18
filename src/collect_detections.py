"""Extract sufficient statistics for AP and timely annotation coverage from private prediction files."""
import argparse,sys
from stat_common import *
from metrics import load_split,prepare,summarize,unit_tests
from coco_reference import coco_reference

def collect(key,model,mode,split,source,trial=''):
    ds=project(model)
    base=ROOT/'smoke'/trial if trial else ROOT
    folder=base/('analysis/cpu' if source=='torch' else 'board/raw')
    if source=='torch':
        folder=folder/model/split
        info=read_json(folder/'complete.json')
        require(info['tag']==model and info['split']==split and info['trial']==trial,'CPU identity')
        require(info['epoch']==(1 if trial else 100),'endpoint')
        expected=info['hashes']
        require({s.name:sha(s) for s in (folder/'predictions').glob('*.txt')}==expected,'CPU predictions',key)
        model_sha=info['checkpoint']
        binary=info['code']
    else:
        folder=folder/key
        success=read_json(folder/'successful.json')
        verify=read_json(folder/'verified.json')
        require(verify['passed'] and verify['sha256']==sha(folder/'successful.json'),'board pull',key)
        expected=read_json(folder/'text_hashes.json')
        require({s.stem:sha(s) for s in (folder/'predictions').glob('*.txt')}==expected,'RKNN predictions',key)
        model_sha=success['model_sha256']
        binary=success['binary_sha256']
        active=read_json(folder/'checks.json')
    manifest=ROOT/'data'/ds/'manifest.csv'
    subset=[r['image'] for r in read(manifest) if r['split']==split][:8] if trial else None
    names,data=load_split(ROOT,ds,split,folder/'predictions',subset=subset)
    nc=len(names)
    require(nc==(4 if ds=='belt' else 6),'class count')
    ids=ids_for(ds,split)
    prep=prepare(data,nc)
    inds=sorted(prep)
    require(trial or set(inds)==set(ids),'scope',key)
    classified=folder/'predictions'
    samples=[]
    det={x['image']:x for x in read(folder/'frames.csv')} if source=='rk' else {}
    for name in inds:
        g,m=prep[name]
        gt,pr,_=data[name]
        require(len(pr)==0 or np.all(np.diff(pr[:,1])<=0),'prediction order',key,name)
        tp25=sum(int(hits[scores>=.25,0].sum()) for ng,scores,hits in m.values())
        text=sha(classified/(Path(name).stem+'.txt'))
        samples.append(dict(image_id=ids[name],group=g,gt=len(gt),pred=len(pr),pred25=int((pr[:,1]>=.25).sum()),tp25=tp25,text_sha256=text))
        samples[-1].update(lowest=float(pr[-1,1]) if len(pr) else None,
                           at_lowest=int(np.count_nonzero(pr[:,1]==pr[-1,1])) if len(pr) else 0)
        if source=='rk':
            require(len(pr)==int(det[name]['detections']),'prediction count',key,name)
    coco,cc,coco_ranks=coco_reference(names,data,640 if ds=='belt' else 200,True)
    for c,u in enumerate(cc):
        require((u['coco_AP50'] is None)==(sum(prep[x][1][c][0] for x in inds)==0),'COCO support')
    scopes={'all':inds}
    if ds=='belt' and split=='test' and source=='rk' and mode=='u8_nhwc':
        groups=sorted({v[0] for v in prep.values()})
        require(len(groups)==7,'number of groups')
        for g in groups:
            scopes['only_'+g]=[i for i in inds if prep[i][0]==g]
            scopes['omit_'+g]=[i for i in inds if prep[i][0]!=g]
    rows=[]
    for scope,selection in scopes.items():
        allow=bool(trial or (ds=='belt' and (split=='val' or scope!='all')))
        total,parts=summarize(names,prep,selection,allow_missing=allow)
        if scope=='all':macro=total
        for c,r in enumerate(parts):
            records=[prep[i][1][c] for i in selection]
            scores=np.concatenate([p for n,p,y in records])
            order=np.argsort(-scores,kind='stable')
            hit=np.concatenate([y for n,p,y in records])[order]
            ranks=[(np.flatnonzero(s)+1).tolist() for s in hit.T]
            # Reporting rule for exact ties in F1, leaving the AP calculations unchanged.
            if ranks[0] and r['gt']:
                a,b=1,ranks[0][0]
                for i,j in enumerate(ranks[0],1):
                    if i*(b+int(r['gt']))>a*(j+int(r['gt'])):a,b=i,j
                r.update(P=a/b,R=a/int(r['gt']),F1_score_threshold=float(scores[order[b-1]]))
            tie=len(scores)-len(np.unique(scores))
            row=dict(scope=scope,cls=c,name=r['name'],images=len(selection),groups=total['groups'] if ds=='belt' else '',positive_images=r['positive_images'],gt=r['gt'],pred=len(scores),ties=tie,f1_score=r['F1_score_threshold'],tp_ranks=rankings(ranks))
            row.update({'audit_'+k:r[k] for k in ('P','R','AP50','AP5095')})
            if scope=='all':
                n,ci=coco_ranks[c]
                row.update(coco_n=n,coco_ranks=rankings(ci),**{'audit_'+k:v for k,v in cc[c].items()})
            rows.append(row)
    dest=base/'records/detection'/key
    save(dest/'ranks.csv',rows)
    save(dest/'images.csv',samples)
    info=dict(id=key,dataset=ds,split=split,source=source,model=model,mode=mode,model_sha256=model_sha,binary_or_code_sha256=binary,manifest_sha256=sha(manifest),ranks_sha256=sha(dest/'ranks.csv'),images_sha256=sha(dest/'images.csv'),metric_code=sha(ROOT/'src/metrics.py'),extract_code=sha(__file__),coco_code=sha(ROOT/'src/coco_reference.py'),zero_output=sum(s['pred']==0 for s in samples))
    dump(dest/'index.json',info)
    print(key,macro['gt'],macro['pred'],'AP',macro['AP50'],macro['AP5095'],'COCO',coco,flush=True)
    return rows
def tasks():
    for tag in dict.fromkeys(r['training'] for r in models()):
        for split in ['test','val']:yield (cpu_id(tag,split),tag,'torch',split,'torch')
    for r in matrix():
        if r['phase'] in ('predict','check'):yield (r['id'],r['model'],r['mode'],r['split'],'rk')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--match',nargs='*',default=[])
    p.add_argument('--trial',default='')
    a=p.parse_args()
    unit_tests()
    if a.trial:
        for m in ['belt_M','neu_Y']:collect(cpu_id(m,'train'),m,'torch','train','torch',a.trial)
    else:
        jobs=[q for q in tasks() if not a.match or any(s in q[0] for s in a.match)]
        require(len(jobs),'empty job list')
        for job in jobs:collect(*job)
