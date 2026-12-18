"""Semantic transfer from the verified COCO model. The M stages never take tensors from unrelated Y blocks."""
from record import root,sha as H
import hashlib,json
P=root/'external'
def need(test,*reason):
    if not test:raise ValueError(reason)
import torch
def digest(m):
    h=hashlib.sha256()
    for k,t in m.state_dict().items():
        h.update(k.encode());h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def transfer(net,arch,do):
    before=digest(net)
    params=dict(net.named_parameters())
    if not do:return dict(initial_random=before,initial=before,tensors=0,parameters=0)
    weights=P/'yolo11n.pt'
    check=json.loads((root/'protocol/PA_training.json').read_text())
    need(H(weights)==check['coco']=='0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1','pretrain integrity')
    ck=torch.load(weights,map_location='cpu',weights_only=False)
    ref=(ck['ema'] if ck.get('ema') is not None else ck['model']).float().eval()
    need(len(ref.names)==80 and ref.names[0]=='person' and len(ref.model)==24,'public source')
    need(len(net.model)==(24 if arch=='Y' else 20) and net.model[-1].nc==4,'graph')
    # Same structural position from SPPF to the three-scale detection head, plus the RGB stem.
    remap={i:(i if arch=='Y' or i==0 else i+4) for i in range(len(net.model)) if arch=='Y' or i==0 or i>=5}
    for i,j in remap.items():
        need(type(net.model[i])==type(ref.model[j]),'layer class',i,j)
    state=net.state_dict();src=ref.state_dict()
    xfer={};trace=[]
    for key,t in state.items():
        pref,idx,path=key.split('.',2)
        i=int(idx)
        sk=f'model.{remap[i]}.{path}' if i in remap else ''
        why='transfer'
        if not sk:why='architecture specific'
        elif sk not in src:why='absent'
        elif tuple(t.shape)!=tuple(src[sk].shape):why='shape'
        if why=='transfer':
            need(not(i==len(net.model)-1 and path.startswith('cv3.') and path.split('.')[2]=='2'),'class readout',key)
            xfer[key]=src[sk]
        trace.append(dict(target=key,origin=sk,outcome=why,shape=list(t.shape),source_shape=list(src[sk].shape) if sk in src else None,n_param=t.numel() if key in params else 0))
    net.load_state_dict(xfer,strict=False)
    need(all(torch.equal(net.state_dict()[k],v) for k,v in xfer.items()),'transfer values')
    n=sum(x['n_param'] for x in trace if x['outcome']=='transfer')
    need(len(xfer)>100 and n>300000 and n<sum(v.numel() for v in params.values()),'transfer count',len(xfer),n)
    return dict(initial_random=before,initial=digest(net),sha256=H(weights),mapping=remap,tensors=len(xfer),parameters=n,source_train_dataset=str(ck.get('train_args',{}).get('data')),details=trace)
