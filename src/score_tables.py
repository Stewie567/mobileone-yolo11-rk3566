"""Post-hoc diagnosis of low scores. Never changes a threshold, prediction or timing record."""
from stat_common import *
import argparse,re
def collect(partial=False):
    dest=[]
    files=list((ROOT/'board/score').glob('*/*.csv'))
    paths={p.stem:p for p in files}
    expected=[r['model'] for r in models()]
    require(len(paths)==len(files) and (set(paths)<=set(expected) if partial else set(paths)==set(expected)),'score runs')
    for m in expected:
        if m not in paths:continue
        p=paths[m];batch=p.parent.name
        hashes={b:a for a,b in re.findall(r'^([0-9a-f]{64})  (.*)$',(p.parent/'run.txt').read_text(encoding='utf8'),re.M)}
        for n in ['score_probe.sh','score_probe.cc','src/decoder.hpp','src/engine.hpp']:
            require(hashes[n]==sha(ROOT/'board'/n),n)
        model=hashes['models/'+m+'.rknn']
        require(sha(p)==hashes['score/'+batch+'/'+m+'.csv'],'score csv')
        require(any(sha(x)==model for x in (ROOT/'quantization'/m).glob('*/'+m+'.rknn')),'model')
        ds=project(m);order=read(ROOT/'data'/ds/'smoke.csv')[:8]
        expected_order=''.join(r['image']+'\n' for r in order)
        require(hashes['smoke/v1/data/'+ds+'_train/order.txt']==hashlib.sha256(expected_order.encode()).hexdigest(),'training probes',m)
        for r in read(p):
            stimulus=order[int(r['index'])]
            require(stimulus['split']=='train' and sha(ROOT/'data'/ds/'images/train'/stimulus['image'])==stimulus['sha256'],'probe')
            dest.append(dict(model=m,model_sha256=model,probe_sha256=hashes['score/score_probe'],file_sha256=sha(p),image_sha256=stimulus['sha256'],**r))
    save(ROOT/'records/board/score_probes.csv',dest)
    log=ROOT/'logs/layout.out'
    if log.is_file() or not partial:
        text=log.read_text(encoding='utf8')
        hashes={b:a for a,b in re.findall(r'^([0-9a-f]{64})  (.*)$',text,re.M)}
        for n in ['layout_probe.sh','layout_probe.cc','src/decoder.hpp','src/engine.hpp']:
            require(hashes[n]==sha(ROOT/'board'/n),n)
        src=ROOT/'board/layout.csv'
        require(sha(src)==hashes['layout/layout.csv'],'probe output')
        require(text.count('Meet unsupported src layout for normalize: NCHW')==text.count('normalize error(-1)')==24,'probe diagnostic')
        model=hashes['models/belt_M_H6.rknn']
        image=read(ROOT/'data/belt/smoke.csv')
        save(ROOT/'records/board/layout_probe.csv',[dict(model='belt_M_H6',model_sha256=model,
             image_sha256=image[int(u['index'])]['sha256'],binary_sha256=hashes['layout/layout_probe'],
             probe_log_sha256=sha(log),file_sha256=sha(src),**u) for u in read(src)])

def make(output,partial=False):
    results=[];retained=[];rgb={}
    groups=groupby(read(ROOT/'records/board/score_probes.csv'),['model'])
    expected={m['model'] for m in models()}
    if not partial:require({m for m, in groups}==expected,'models')
    for (m,),rows in groups.items():
        ds=project(m);nc=len(class_names(ds))
        order=read(ROOT/'data'/ds/'smoke.csv')[:8]
        require([(int(r['index']),int(r['grid'])) for r in rows]==[(i,g) for i in range(8) for g in (80,40,20)],'map coverage')
        require(len({r['probe_sha256'] for r in rows})==1,'binary')
        for r in rows:
            j=int(r['index']);n=int(r['grid'])**2
            require(order[j]['sha256']==r['image_sha256'] and order[j]['split']=='train','training probes')
            require(int(r['classes'])==nc and int(r['values'])==n*nc and 0<int(r['at_minimum'])<=n*nc,'shape')
            require(0<=int(r['all_equal_cells'])<=int(r['highest_tied'])<=int(r['accepted_cells'])<=n,'tie counts')
            require(float(r['minimum'])<=float(r['maximum']) and float(r['largest_abs_diff'])>=0,'range')
            require((int(r['changed'])==0)==(float(r['largest_abs_diff'])==0),'differences')
            require(rgb.setdefault((ds,j),r['rgb_sha256'])==r['rgb_sha256'],'shared RGB')
            require(all(re.fullmatch('[a-f0-9]{64}',v) for k,v in r.items() if k.endswith('_sha256')),'hash')
        if not partial:require(all(r['model_sha256']==read_json(ROOT/'records/detection'/ref_id(m,'test')/'index.json')['model_sha256'] for r in rows),'probe model')
        lo=min(float(r['minimum']) for r in rows)
        results.append(dict(model=m,split='train',images=8,maps=len(rows),cells=sum(int(r['grid'])**2 for r in rows),classes=nc,
                       types='|'.join(sorted({r['native_type'] for r in rows})),minimum=lo,
                       at_minimum=sum(int(r['at_minimum']) for r in rows if float(r['minimum'])==lo),
                       largest_abs_diff=max(float(r['largest_abs_diff']) for r in rows),
                       **{k:sum(int(r[k]) for r in rows) for k in ('values','changed','accepted_cells','highest_tied','all_equal_cells')}))
    save(output/'score_probes.csv',results)
    for source in sorted((ROOT/'records/detection').glob('*/index.json')):
        meta=read_json(source);p=source.parent/'images.csv'
        require(sha(p)==meta['images_sha256'],'predictions')
        rows=read(p)
        scores=[float(r['lowest']) for r in rows if r['lowest']]
        lo=min(scores) if scores else None
        require(all((int(r['pred'])==0)==(r['lowest']=='')==(int(r['at_lowest'])==0) and 0<=int(r['at_lowest'])<=int(r['pred'])<=128 for r in rows),'score counts')
        retained.append(dict(**{k:meta[k] for k in ('id','dataset','model','split','source','mode')},images=len(rows),empty_images=len(rows)-len(scores),
            cap_images=sum(int(r['pred'])==128 for r in rows),minimum=lo,at_minimum=sum(int(r['at_lowest']) for r in rows if r['lowest'] and float(r['lowest'])==lo),
            **{k:sum(int(r[k]) for r in rows) for k in ('pred','pred25','tp25')}))
    if not partial:require(len(retained)==39,'retained score sets')
    save(output/'retained_scores.csv',retained)
    if (ROOT/'records/board/layout_probe.csv').is_file() or not partial:
        layout=read(ROOT/'records/board/layout_probe.csv')
        runs=read(ROOT/'records/board/runs.csv')
        check=ref_id('belt_M_H6','test','u8_nchw')
        run,=[s for s in runs if s['id']==check]
        require(all(int(s[k])==0 for s in runs if s['id']!=check for k in ('normalization_errors','layout_errors')),'other RKNN errors')
        formal=[row for row in read(ROOT/'records/board/check.csv.gz') if row['id']==check]
        cases=['reference','planar','planar_as_packed','packed_as_planar','host_restored','repeat_planar','repeat_reference']
        require(len(layout)==56 and len(formal)==222,'scope of layout checks')
        details=[]
        for (i,),block in groupby(layout,['index']).items():
            require([u['case'] for u in block]==cases and all(s['model_sha256']==run['model_sha256'] for s in block),'layout sequence')
            require(all(s['image_sha256']==read(ROOT/'data/belt/smoke.csv')[int(i)]['sha256'] for s in block),'training identity')
            require(block[0]['payload_sha256']==rgb[('belt',int(i))],'payload and score probe')
            for j,u in enumerate(block):
                require((u['declared']=='NCHW')==(j in (1,3,5)),'layout declaration')
                require((u['payload_sha256']==block[0]['payload_sha256'])==(j in (0,3,4,6)),'planar round trip')
                require(u['payload_sha256']==block[1]['payload_sha256'] if j in (1,2,5) else True,'planar bytes')
                details.append(dict(case=u['case'],declared=u['declared'],images=1,detections=int(u['detections']),
                     same_as_reference=int(u['output_sha256']==block[0]['output_sha256']),
                     same_as_previous=int(u['output_sha256']==block[j-1]['output_sha256']) if j else None))
        out=[]
        for (name,),rows in groupby(details,['case']).items():
            out.append(dict(case=name,declared=rows[0]['declared'],images=len(rows),detections=sum(r['detections'] for r in rows),
                     same_as_reference=sum(r['same_as_reference'] for r in rows),
                     same_as_previous=sum(r['same_as_previous'] for r in rows) if name!='reference' else None))
        out.append(dict(case='formal_test',declared='NCHW',images=len(formal),detections=sum(int(q['detections']) for q in formal),
                        same_as_reference=len(formal)-int(run['raw_mismatches']),unique_hashes=len({r['raw_sha256'] for r in formal}),
                        warm=int(run['warm']),normalization_errors=int(run['normalization_errors']),layout_errors=int(run['layout_errors'])))
        save(output/'layout_probe.csv',out)
    print(len(results),'diagnostic sets and',len(retained),'retained-score sets')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--collect',action='store_true');p.add_argument('--partial',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    a=p.parse_args()
    if a.collect:collect(a.partial)
    make(a.output,a.partial)
