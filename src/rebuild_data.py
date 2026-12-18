"""Rebuild the recorded fixed splits from user-provided public exports. No data download."""
import argparse,csv,xml.etree.ElementTree as ET,random,zipfile
from stat_common import *
def digest(b):return hashlib.sha256(b).hexdigest()
def canonical(name):
    return Path(name).stem.lower().replace('rolled_in_scale','rolled-in_scale')
def convert_neu(data,stem):
    """Use original XML extrema and object order, with no VOC offset or inclusive adjustment."""
    root=ET.fromstring(data)
    require(canonical(root.findtext('filename'))==stem,'image name',stem)
    require([int(root.findtext('size/'+k)) for k in ('width','height')]==[200,200],'dimensions')
    lines=[]
    names=class_names('neu')
    for node in root.findall('object'):
        cls=names.index(node.findtext('name').strip())
        x,y,u,v=[float(node.findtext('bndbox/'+key)) for key in ('xmin','ymin','xmax','ymax')]
        require(0<=x<u<=200 and 0<=y<v<=200,'XML extents')
        # Preserve multiplication order and line endings for byte-level reproducibility.
        lines.append(' '.join(map(str,[cls,(u+x)*.5*.005,(y+v)*.5*.005,(u-x)*.005,(v-y)*.005]))+'\r\n')
    return ''.join(lines).encode('ascii')
def select(rows,n):
    rng=random.Random(42)
    strata=groupby(sorted(rows,key=lambda r:r['image']),['group','classes'])
    quota={g:n*len(v)//len(rows) for g,v in strata.items()}
    ranked=sorted(strata,key=lambda g:(-(n*len(strata[g])%len(rows)),g))
    for g in ranked[:n-sum(quota.values())]:quota[g]+=1
    out=[]
    for g in sorted(strata):
        rng.shuffle(strata[g]);out.extend(strata[g][:quota[g]])
    rng.shuffle(out)
    require(len(out)==len({r['pixels'] for r in out})==n,'distinct calibration images')
    return out
def verify_manifest(ds):
    d=ROOT/'data'/ds
    manifest=read(d/'manifest.csv')
    require(len(manifest)==len({r['image'] for r in manifest})==(2252 if ds=='belt' else 1800),'images')
    names=class_names(ds)
    require(names==(['block','foreign','hole','crack'] if ds=='belt' else ['crazing','inclusion','patches','pitted_surface','rolled-in_scale','scratches']),'mapping')
    require(all(len({q['split'] for q in g})==1 for g in groupby(manifest,['pixels']).values()),'pixel overlap')
    if ds=='belt':
        primary=groupby(manifest,['primary_group']);groups=groupby(manifest,['group'])
        require(len(primary)==23 and len(groups)==11 and all(len(set(x['group'] for x in v))==1 for v in primary.values()),'scene map')
        require(all(len(set(x['split'] for x in v))==1 for v in groups.values()),'scene leakage')
        require({x['group'] for x in manifest if x['split']=='test' and int(x['hole'])+int(x['crack'])}=={'0004'},'rare class scope')
    split=groupby(manifest,['split']);samples={}
    for sp,n,boxes in zip(('train','val','test'),([1489,541,222] if ds=='belt' else [1440,180,180]),([4988,1084,448] if ds=='belt' else [3352,430,407])):
        rows=split[sp,]
        require(len(rows)==n and sum(int(r['boxes']) for r in rows)==boxes,'split',ds,sp)
        if ds=='neu':require(set(Counter(x['group'] for x in rows).values())=={n//6},'NEU stratum')
        for r in rows:
            require(r['image']==Path(r['image']).name and r['image'].lower().endswith('.jpg') and int(r['boxes'])==sum(int(r[k]) for k in names),'manifest row')
        if sp=='train':samples['calibration']=select(rows,500)
        else:
            o=sorted(rows,key=lambda r:r['image']);random.Random(42).shuffle(o)
            samples['order_'+sp]=o
        if sp=='val' and ds=='belt':
            require(not sum(int(r['hole']) for r in rows),'unsupported holes')
            samples['diagnostic']=select(rows,35)
    for key,seq in samples.items():
        target=read(d/(key+'.csv'))
        require(len(target)==len(seq) and all(int(x['index'])==i and all(v==seq[i][k] for k,v in x.items() if k!='index') for i,x in enumerate(target)),'sample selection',key)
    c=samples['calibration']
    require(min(sum(int(r[k]) for r in c) for k in names)>0 and {r['group'] for r in c}=={r['group'] for r in split['train',]},'calibration support')
    if ds=='belt':require(sum(int(r['hole']) for r in c)==118 and sum(int(r['hole'])>0 for r in c)==26,'hole coverage')
    hs=[int(r['phash'],16) for r in manifest];pairs=0;cross=0
    for i,h in enumerate(hs):
        for j in range(i):
            if (h^hs[j]).bit_count()<=6:
                pairs+=1;cross+=manifest[i]['split']!=manifest[j]['split']
    audit=read_json(d/'audit.json')
    require((pairs,cross)==(audit['near_pairs'],audit['cross_split_hits']),'near match totals')
    print(ds,len(manifest),'images',sum(int(r['boxes']) for r in manifest),'boxes',len(c),'calibration',cross,'cross-split pHash pairs')
    return manifest
def index_by_stem(files,ext):
    out={}
    for name in files:
        if not name.lower().endswith(ext) or Path(name).name.startswith('._'):continue
        k=canonical(name)
        require(k not in out,'duplicate source name',name)
        out[k]=name
    return out
def write_checked(path,b):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.write_bytes(b)
    else:require(path.read_bytes()==b,'different file already present',path)
def rebuild(ds,source,into=None):
    d=ROOT/'data'/ds
    records=verify_manifest(ds)
    if source is None:return
    import cv2
    cv2.setNumThreads(1)
    z=None
    if source.is_file():
        z=zipfile.ZipFile(source);files=z.namelist();get=z.read
    else:
        files=[p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()]
        def get(name):return (source/name).read_bytes()
    images=index_by_stem(files,'.jpg')
    if ds=='belt':
        ann=index_by_stem([n for n in files if 'labels' in Path(n).parts],'.txt')
    else:
        ann=index_by_stem(files,'.xml')
        checks={canonical(r['name']):r for r in read(d/'xml_check.csv')}
    require(len(records)==len(images)==len(ann) and set(images)==set(ann),'source inventory')
    if into:
        dest=into/ds
        require(not source.is_dir() or (source.resolve()!=dest.resolve() and source.resolve() not in dest.resolve().parents),'separate target')
    for r in records:
        image=r['image'];stem=canonical(image)
        buf=get(images[stem]);lab=get(ann[stem])
        if ds=='neu':
            require(digest(lab)==checks[stem]['xml_sha256'],'XML source',stem)
            lab=convert_neu(lab,stem)
        require(digest(buf)==r['sha256'] and digest(lab)==r['label_sha256'],'input hash',image)
        rgb=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
        require(rgb.shape==(int(r['height']),int(r['width']),3) and digest(rgb.tobytes())==r['pixels'],'decoded pixels',image)
        gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
        block=cv2.dct(cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8]
        require(np.packbits(block>np.median(block)).tobytes().hex()==r['phash'],'pHash',image)
        lines=[s.split() for s in lab.decode('utf-8-sig').splitlines() if s.strip()]
        require(len(lines)==int(r['boxes']) and len(lines)-len({tuple(map(float,s)) for s in lines})==int(r['duplicates']),'box count')
        classes=Counter()
        for line in lines:
            cid=int(line[0]);u,v,w,h=map(float,line[1:])
            require(0<=cid<len(class_names(ds)) and w>0 and h>0 and min(u-w/2,v-h/2)>=-1e-6 and max(u+w/2,v+h/2)<=1.000001,'YOLO box',image)
            classes[cid]+=1
        require(all(classes[c]==int(r[name]) for c,name in enumerate(class_names(ds))),'support',image)
        if into:
            write_checked(dest/'images'/r['split']/image,buf)
            write_checked(dest/'labels'/r['split']/(Path(image).stem+'.txt'),lab)
    if z:z.close()
    if into:
        import yaml
        def yml(**k):return yaml.safe_dump(dict(path=dest.resolve().as_posix(),names=class_names(ds),**k),sort_keys=False).encode()
        write_checked(dest/'data.yaml',yml(train='images/train',val='images/val',test='images/test'))
        first=read(d/'calibration.csv')[:32]
        write_checked(dest/'smoke.txt',''.join((dest.resolve()/'images/train'/r['image']).as_posix()+'\n' for r in first).encode())
        write_checked(dest/'smoke.yaml',yml(train='smoke.txt',val='smoke.txt'))
    print('Verified exact pixels, image bytes, class counts and YOLO labels:',ds,len(records))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--belt',type=Path,help='YOLO11 export, zip or root directory')
    p.add_argument('--neu',type=Path,help='NEU-DET archive with XML, zip or directory')
    p.add_argument('--materialize',action='store_true',help='write verified copies in data/')
    p.add_argument('--into',type=Path,help='alternative output root')
    a=p.parse_args()
    for ds in ['belt','neu']:rebuild(ds,getattr(a,ds),a.into or (ROOT/'data' if a.materialize else None))
