"""Score-gate counts on eight training images per protocol."""
import re
from stat_common import *

def run(base,output):
    results=[];rgb={};selection={}
    groups=groupby(read(base/'board/score_probes.csv'),['model'])
    expected=lookup(read(base/'models.csv'),['model'])
    train={r['sha256'] for r in read(base/'partition.csv') if r['split']=='train'}
    require(set(groups)==set(expected),'models')
    for (m,),rows in groups.items():
        nc=len(CLASSES)
        require([(int(r['index']),int(r['grid'])) for r in rows]==[(i,g) for i in range(8) for g in (80,40,20)],'map coverage')
        for r in rows:
            j=int(r['index']);n=int(r['grid'])**2
            require(r['image_sha256'] in train and selection.setdefault(j,r['image_sha256'])==r['image_sha256'],'training probes')
            require(int(r['classes'])==nc and int(r['values'])==n*nc and 0<int(r['at_minimum'])<=n*nc,'shape')
            require(0<=int(r['all_equal_cells'])<=int(r['highest_tied'])<=int(r['accepted_cells'])<=n,'tie counts')
            require(float(r['minimum'])<=float(r['maximum']) and float(r['largest_abs_diff'])>=0,'range')
            require((int(r['changed'])==0)==(float(r['largest_abs_diff'])==0),'differences')
            require(rgb.setdefault(j,r['rgb_sha256'])==r['rgb_sha256'],'shared RGB')
            require(all(re.fullmatch('[a-f0-9]{64}',v) for k,v in r.items() if k.endswith('_sha256')),'hash')
        require(all(r['model_sha256']==expected[m,]['rknn_sha256'] for r in rows),'probe model')
        lo=min(float(r['minimum']) for r in rows)
        results.append(dict(model=m,split='train',images=8,maps=len(rows),cells=sum(int(r['grid'])**2 for r in rows),classes=nc,
                       types='|'.join(sorted({r['native_type'] for r in rows})),minimum=lo,
                       at_minimum=sum(int(r['at_minimum']) for r in rows if float(r['minimum'])==lo),
                       largest_abs_diff=max(float(r['largest_abs_diff']) for r in rows),
                       **{k:sum(int(r[k]) for r in rows) for k in ('values','changed','accepted_cells','highest_tied','all_equal_cells')}))
    save(output/'score_probes.csv',results)
