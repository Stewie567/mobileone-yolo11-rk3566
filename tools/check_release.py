"""Offline checks for a clean, public checkout. Ignores only Git and Python bytecode caches."""
import argparse,ast,csv,gzip,hashlib,json,re,subprocess,sys,io
from pathlib import Path
from urllib.parse import unquote,urlsplit
ROOT=Path(__file__).resolve().parents[1]
LIST='provenance/release_files.sha256'
EXT={'.md','.txt','.py','.csv','.json','.yaml','.sh','.cc','.cpp','.hpp','.h','.gz','.sha256','.gitignore','.gitattributes'}
PROHIBITED=re.compile(r'(?:[A-Za-z]:[\\/]{1,2}(?:Users|Program Files|DataSet|anaconda)|/(?:mnt/[a-z]|home/[^/$\s]+|Users/[^/]+)/|(?:192[.]168|10[.]\d{1,3}|172[.](?:1[6-9]|2\d|3[01]))[.]\d{1,3}[.]\d{1,3}\b|gh[pousr]_[a-zA-Z0-9]{30,}|github_pat_[a-zA-Z0-9_]{32,}|sk-[A-Za-z0-9_-]{40,}|BEGIN (?:OPENSSH|RSA|EC|DSA) PRIVATE KEY|https?://[^/\s]+:[^/@\s]+@)',re.I)
def ok(v,*why):
    if not v:raise ValueError(why)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def listed():
    return {f.relative_to(ROOT).as_posix():f for f in ROOT.rglob('*') if f.is_file() and not any(k in ('.git','__pycache__') for k in f.relative_to(ROOT).parts)}
SIGNED=re.compile(r'[+-](?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?')
def inactive(x):
    if x.startswith(('\r','\n','\t','\ufeff')):return False
    return not x.lstrip().startswith(('=','@','+','-','\ufeff')) or SIGNED.fullmatch(x) is not None
def checked_csv(txt,p):
    reader=csv.reader(io.StringIO(txt,newline=''))
    head=next(reader)
    ok(head and len(set(head))==len(head) and all(x and inactive(x) for x in head),p,'columns')
    count=0
    for count,r in enumerate(reader,1):
        ok(len(r)==len(head),p,'rectangular row',count)
        ok(all(inactive(v) for v in r),p,'active CSV content',count)
    ok(count>0,p,'empty')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--git',action='store_true',help='also require the complete Git index to match the directory')
    ap.add_argument('--require-clean',action='store_true')
    args=ap.parse_args()
    paths=listed()
    if args.git or args.require_clean:
        def git(*cmd):return subprocess.check_output(['git','-C',str(ROOT),*cmd]).decode()
        ok(set(git('ls-files','-z').strip('\0').split('\0'))==set(paths),'tracked inventory')
        if args.require_clean:ok(not git('status','--porcelain=v1'),'checkout changed')
    hashes={}
    for line in paths[LIST].read_text().splitlines():
        digest,name=line.split('  ',1)
        ok(re.fullmatch('[0-9a-f]{64}',digest) and name not in hashes,'manifest entry',name)
        hashes[name]=digest
    ok(set(hashes)==set(paths)-{LIST},'inventory',set(hashes)^set(paths))
    links=0
    for name,p in sorted(paths.items()):
        ok(not p.is_symlink() and ROOT in p.resolve().parents,'linked content',name)
        ok(name=='studies/conveyor-deployment/SHA256SUMS' or p.name in ('LICENSE','.gitignore','.gitattributes') or p.suffix in EXT,'file extension',name)
        ok(not any(x in Path(name).parts for x in ('images','labels','weights','training','predictions','external','smoke','scratch','__pycache__')),'restricted location',name)
        ok(p.stat().st_size<20*1024**2,'unusually large file',name)
        if name!=LIST:ok(sha(p)==hashes[name],'SHA-256 mismatch',name)
        if p.suffix=='.gz':
            ok(name.endswith('.csv.gz'),'compression',name)
            content=gzip.decompress(p.read_bytes())
        else:content=p.read_bytes()
        ok(b'\0' not in content,'non-text content',name)
        t=content.decode('utf-8-sig')
        ok(not PROHIBITED.search(t),'private content pattern',name)
        if name.endswith(('.csv','.csv.gz')):checked_csv(t,name)
        if name.endswith('.py'):ast.parse(t,filename=name)
        if name.endswith('.json'):json.loads(t)
        if name.endswith('.sh'):ok(b'\r' not in content,'shell line endings',name)
        if p.suffix=='.md':
            for url in re.findall(r'\[[^\]]+\]\(([^)]+)\)',t):
                u=urlsplit(url)
                if u.scheme:
                    ok(u.scheme=='https' and u.hostname and not u.username,'link',url)
                    continue
                ok(not u.netloc and not u.path.startswith('/'),'relative link',url)
                if u.path:
                    q=(p.parent/unquote(u.path)).resolve()
                    ok(ROOT in q.parents and q.exists(),'broken internal link',name,url)
                    links+=1
    doc=json.loads(paths['protocol/frozen.json'].read_text())
    for rel,digest in doc['hashes'].items():ok(sha(paths[rel])==digest,'locked input',rel)
    ok(paths['configs/boundaries_paper.json'].read_bytes()==paths['protocol/boundaries.json'].read_bytes(),'boundary source')
    for ds,file in [('belt','conveyor'),('neu','neu')]:
        names=json.loads(paths['data/'+ds+'/audit.json'].read_text())['names']
        ok(paths['configs/'+file+'_classes.txt'].read_text().splitlines()==names,'class order')
    provenance=json.loads(paths['provenance/mobileone_upstream.json'].read_text())
    for label,key in [('LICENSE','license_sha256'),('ACKNOWLEDGEMENTS','acknowledgements_sha256')]:
        ok(sha(paths['provenance/'+label+'-Apple-MobileOne.txt'])==provenance[key],'upstream licence',label)
    def read_json(name):return json.loads(paths[name].read_text(encoding='utf8'))
    def read_table(name):return list(csv.DictReader(paths[name].read_text(encoding='utf-8-sig').splitlines()))
    software=read_json('provenance/software.json')
    implementation=read_json('provenance/implementation.json')
    validation=read_json('provenance/validation.json')
    ok(doc['study_freeze_sha256']==implementation['freeze_sha256']==validation['freeze'],'protocol identity')
    for label,h in software['environment_sha256'].items():
        ok(sha(paths['environments/'+label+'.txt'])==h,'environment',label)
    for name,rev in implementation['routines'].items():
        ok(sha(paths[name])==rev['distributed'] and (rev['local']==rev['distributed'])==rev['same_bytes'],'adapter',name)
    for ds,entry in validation['datasets'].items():
        ok(sha(paths['data/'+ds+'/manifest.csv'])==entry['manifest_sha256'],'sample list')
    pixel=validation['pixels']
    ok(sha(paths['records/board/rgb_digests.csv'])==pixel['input'] and len(set(pixel['libraries']))==3,'device RGB audit')
    expected={'belt_test':222,'neu_val':180,'neu_test':180,'belt_calibration':500,'neu_calibration':500,'belt_diagnostic':35}
    ok(set(expected)==set(pixel['checks']),'RGB sets')
    for name,row in pixel['checks'].items():
        decoded=expected[name] if name.endswith(('_test','_val')) else 0
        ok(row['n']==row['prepared_equal']==expected[name] and row['decoded_checked']==row['decoded_equal']==decoded,'pixel counts',name)
    subprocess.run([sys.executable,'-B',str(paths['src/check_pixels.py'])],cwd=ROOT,check=True)
    training=read_table('records/models/training.csv')
    ok(len(training)==4 and sorted(x['training'] for x in training)==sorted(doc['training'])==sorted(validation['training']),'trainings')
    for r in training:
        key=r['training']
        ok(implementation['actual_export_program'][key]==r['export_code_sha256'],'export wrapper')
        ok(implementation['adapter_evidence']['checks'][key]['initial']==r['initial_state'],'initial parameters')
        ok(implementation['actual_training_program'][key]==r['train_code_sha256'],'training wrapper')
        belt=key.startswith('belt_')
        ok(r['classes'].split('|')==read_json('data/'+r['dataset']+'/audit.json')['names'],'classes')
        ok(int(r['transferred'])=={'belt_Y':2546000,'belt_M':1595328}.get(key,0),'initialization')
        ok(r['settings_sha256']==sha(paths['protocol/PA_training.json' if belt else 'protocol/train.json']),'settings',key)
        ok(r['epochs']=='100' and r['seed']=='42' and r['resumptions']=='0','endpoint',key)
    tests=implementation['adapter_evidence']['terminal_exports']
    ok(set(tests)==set(doc['training']),'terminal exports')
    for r in training:
        key=r['training'];case=tests[key]
        ok(case['study']==r['onnx_sha256'] and case['checkpoint']==r['last_sha256'],'endpoint identity',key)
        ok(case['external']==sorted(r['external'].split('|')),'parameter file',key)
        ok(case['images']==(763 if key.startswith('belt_') else 360) and all(case['checks'].values()),'CPU reproduction',key)
        ok(all(sha(paths['src/'+k])==v for k,v in case['sources'].items()),'adapter checks',key)
    models=read_table('records/models/models.csv')
    ok(len(models)==16 and sorted(x['model'] for x in models)==sorted(validation['models'])==sorted(doc['models']),'models')
    ok(all(r['code_sha256']==implementation['actual_compiler_program'][r['model']] for r in models),'compiler')
    ok(sha(paths['records/board/runs.csv'])==validation['run_index_sha256'],'run ledger')
    ledger=read_table('records/board/runs.csv')
    ok(len(ledger)==244 and {x['binary_sha256'] for x in ledger}=={validation['board_binary']}=={software['benchmark_sha256']},'device')
    ok(set(r['phase'] for r in ledger)==set(validation['formal_runs'])==set(validation['observations']),'phases')
    ok(sum(r['model'].startswith('belt_') for r in ledger)==224,'conveyor')
    ok(sum(r['model'].startswith('neu_') for r in ledger)==20,'steel')
    restored=read_table('records/board/batches.csv')
    ok(len(restored)==validation['batches_restored'] and all(r['restored']=='1' and r['original_governors']==r['restored_governors'] for r in restored),'governors')
    for k,count in validation['formal_runs'].items():
        part=[x for x in ledger if x['phase']==k]
        ok(len(part)==count and sum(int(x['count']) for x in part)==validation['observations'][k],'observations',k)
    ok({k.split('/')[-1]:sha(p) for k,p in paths.items() if k.startswith('results/')}==validation['table_hashes'],'result set')
    for key in ['paper_values','figure_sources']:
        ok(sha(paths['analysis/'+key+'.csv'])==validation[key+'_sha256'],'source index',key)
    subprocess.run([sys.executable,'-B',str(paths['studies/conveyor-deployment/tools/check_release.py'])],cwd=ROOT,check=True)
    print('Verified',len(paths),'files and',links,'local links. Study protocol, notices and public metadata passed.')
if __name__=='__main__':main()
