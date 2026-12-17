"""Make a fresh local adapter from a pinned, separately obtained Ultralytics archive."""
from pathlib import Path
import argparse,hashlib,json,zipfile,shutil,ast
ROOT=Path(__file__).resolve().parents[1]
TARGETS={
'train':('ultralytics-8.4.50-py3-none-any.whl','6a611bb9c7d771ceb583971b91360648e810a07c8aa2ba93f61cea275dc78df8'),
'export':('ultralytics_yolo11-0692e9297670acf4cc6d0cec773d7a9493cb8a5f.zip','ddfdd2be7c2f24f514e51d51852d61bc50267647500e83543edb208bf76233ce')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def add_once(text,needle,new):
    if text.count(needle)!=1:raise ValueError('source version mismatch: '+repr(needle))
    return text.replace(needle,new)
def stage(label,archive,parent,compat):
    if sha(archive)!=TARGETS[label][1]:raise ValueError('archive hash mismatch')
    if sha(compat)!='6a8776ea7d8e552a9ceb5e6c47cf37c489c18ab1c05f1d5b4032b718b1c74c1e':raise ValueError('compatibility source hash')
    out=(parent/label).resolve()
    out.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive) as f:
        for p in f.namelist():
            name=p.split('/',1)[-1] if label=='export' else p
            if name.startswith('ultralytics/') and not p.endswith('/'):
                dest=(out/name).resolve()
                if out not in dest.parents:raise ValueError('unsafe member')
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(f.read(p))
    nn=out/'ultralytics/nn'
    folder=nn/'AddModules'
    folder.mkdir()
    shutil.copyfile(compat,folder/'MobileOne.py')
    (folder/'__init__.py').write_bytes(b'from .MobileOne import MobileOne\n')
    path=nn/'tasks.py'
    text=path.read_text(encoding='utf-8')
    text=add_once(text,'\nfrom pathlib import Path\n','\nfrom pathlib import Path\nfrom .AddModules import MobileOne\n')
    marker='            C2fCIB,\n'+('            A2C2f,\n        }\n    )' if label=='train' else '        }:\n            c1, c2 = ch[f], args[0]')
    text=add_once(text,marker,'            MobileOne,\n'+marker)
    # During export the Rockchip fork fuses ordinary BN modules before the branch collapse.
    anchor='            self.info(verbose=verbose)\n'
    text=add_once(text,anchor,'                if hasattr(m, "reparameterize"):\n                    m.reparameterize()\n'+anchor)
    ast.parse(text)
    path.write_bytes(text.encode())
    hashes={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*.py'))}
    (out/'source.json').write_text(json.dumps(dict(kind=label,archive_sha256=sha(archive),sha256=hashes),indent=2)+'\n')
    print('adapted',label,'Python files',len(hashes),'parser',sha(path))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=TARGETS)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'external')
    p.add_argument('--compat',type=Path,default=ROOT/'export/compat/MobileOne.py')
    a=p.parse_args()
    stage(a.kind,a.archive,a.out,a.compat)
