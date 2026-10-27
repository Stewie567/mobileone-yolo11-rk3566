"""Sequential measurement, performance governors restored in finally block."""
import argparse,csv,hashlib,json,os,subprocess,time,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
GOVS=[Path('/sys/devices/system/cpu/cpufreq/policy0/scaling_governor'),Path('/sys/class/devfreq/fde40000.npu/governor'),Path('/sys/class/devfreq/dmc/governor')]
FREQS=[Path('/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq'),Path('/sys/class/devfreq/fde40000.npu/cur_freq'),Path('/sys/class/devfreq/dmc/cur_freq')]
def read(p):
    try:return p.read_text().strip()
    except OSError:return 'unavailable'
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['smoke','formal'])
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True,help='Shared root for separate fresh smoke and formal directories')
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--labels',type=Path,default=REPO/'configs/conveyor_classes.txt')
    args=p.parse_args()
    ROOT=args.output_dir.resolve();ROOT.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_LABELS']=str(args.labels.resolve())
    assert os.getuid()==0,'sudo required to set and restore governors'
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'));models=manifest['models']
    base=args.manifest.resolve().parent
    for m in models:
        m['path']=str((base/Path(m['path'])).resolve())
        m['historical_predictions']=str((base/Path(m['historical_predictions'])).resolve())
        if hashlib.sha256(Path(m['path']).read_bytes()).hexdigest()!=m['sha256']:raise ValueError('Model hash mismatch: '+m['label'])
    manifest['image_directory']=str((base/Path(manifest['image_directory'])).resolve())
    images=Path(manifest['image_directory'])
    expected={x['name']:x['sha256'] for x in manifest['images']}
    actual={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in images.iterdir() if x.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}}
    if len(expected)!=234 or actual!=expected:raise ValueError('Image identity mismatch')
    labels=[m['label'] for m in models]
    if len(set(labels))!=len(labels) or any(not x.replace('-','').isalnum() for x in labels):raise ValueError('Invalid model IDs')
    for order in manifest['formal_orders']:
        if sorted(order)!=list(range(len(models))):raise ValueError('Invalid formal model permutation')
    if len(manifest['formal_orders'])!=3:raise ValueError('Three formal rounds required')
    if args.phase=='formal':
        if not (ROOT/'smoke/VERIFIED').exists():raise ValueError('Smoke predictions must pass first')
        if json.loads((ROOT/'smoke/manifest.json').read_text())!=manifest:raise ValueError('Manifest changed since smoke validation')
        if (ROOT/'smoke/binary_sha256.txt').read_text()!=hashlib.sha256(args.binary.read_bytes()).hexdigest():raise ValueError('Binary changed since smoke validation')
    out=ROOT/args.phase;out.mkdir(exist_ok=False)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'binary_sha256.txt').write_text(hashlib.sha256(args.binary.read_bytes()).hexdigest())
    before={str(p):read(p) for p in GOVS}
    (out/'governors_before.json').write_text(json.dumps(before,indent=2))
    thermals=sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))
    columns=['utc_epoch','round','model','state']+[str(p) for p in FREQS+thermals]
    samples=[];commands=[];proc=None
    def snapshot(r,m,state):samples.append([time.time(),r,m,state]+[read(p) for p in FREQS+thermals])
    try:
        for g in GOVS:g.write_text('performance')
        time.sleep(2)
        assert [int(read(p)) for p in FREQS]==[1800000,900000000,1056000000]
        (out/'governors_locked.json').write_text(json.dumps({str(p):read(p) for p in GOVS},indent=2))
        orders=[list(range(len(models)))] if args.phase=='smoke' else manifest['formal_orders']
        for round_id,order in enumerate(orders,1):
            for mi in order:
                m=models[mi];label=m['label'];dest=out/f'round{round_id}_{label}'
                cmd=[str(args.binary.resolve()),m['path'],manifest['image_directory'],str(dest),'20']
                commands.append({'round':round_id,'model':label,'command':cmd,'start_epoch':time.time()})
                snapshot(round_id,label,'before');print('START',round_id,label,flush=True)
                with (out/f'round{round_id}_{label}.log').open('x') as log:
                    proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    while proc.poll() is None:snapshot(round_id,label,'running');time.sleep(1)
                    assert proc.returncode==0,(label,proc.returncode)
                snapshot(round_id,label,'after')
                summary=json.loads((dest/'summary.json').read_text());assert summary['images']==234
                expected_predictions=Path(m['historical_predictions'])
                actual_predictions=dest/'predictions'
                if {x.name for x in actual_predictions.glob('*.txt')}!={x.name for x in expected_predictions.glob('*.txt')}:
                    raise ValueError('Prediction coverage mismatch: '+label)
                for reference in expected_predictions.glob('*.txt'):
                    if reference.read_text().splitlines()!=(actual_predictions/reference.name).read_text().splitlines():
                        raise ValueError('Predictions changed: '+label+' '+reference.name)
                commands[-1]['summary']=summary;commands[-1]['end_epoch']=time.time()
                print('DONE',round_id,label,summary['processing_fps'],flush=True)
        if args.phase=='smoke':
            comparisons=[]
            for m in models:
                pred=out/f'round1_{m["label"]}'/'predictions';expected=Path(m['historical_predictions'])
                assert {p.name for p in pred.glob('*.txt')}=={p.name for p in expected.glob('*.txt')}
                diffs=[]
                for f in sorted(expected.glob('*.txt')):
                    # line endings are transport details, not numerical differences
                    if f.read_text().splitlines()!=(pred/f.name).read_text().splitlines():diffs.append(f.name)
                comparisons.append({'model':m['label'],'total':234,'different_files':diffs})
            (out/'prediction_comparison.json').write_text(json.dumps(comparisons,indent=2))
            assert all(not c['different_files'] for c in comparisons),'Smoke outputs differ: inspect before formal measurements'
            (out/'VERIFIED').write_text(f'All {len(models)*234} prediction texts identical to historical outputs (normalized line endings).\n')
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        restoration=[]
        for g in GOVS:
            try:
                if before[str(g)]=='unavailable':continue
                g.write_text(before[str(g)]);restoration.append({'path':str(g),'restored':read(g)==before[str(g)]})
            except OSError as exc:restoration.append({'path':str(g),'error':str(exc)})
        (out/'governors_restored.json').write_text(json.dumps(restoration,indent=2))
        (out/'commands.json').write_text(json.dumps(commands,indent=2))
        with (out/'telemetry.csv').open('x',newline='') as f:w=csv.writer(f);w.writerow(columns);w.writerows(samples)
        print('GOVERNORS_RESTORED',restoration,flush=True)
    if not all(x.get('restored',False) for x in restoration):raise RuntimeError('Governor restoration failed; inspect governors_restored.json')
    (out/'COMPLETE').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+'\n')
    print(args.phase.upper()+'_COMPLETE',flush=True)
if __name__=='__main__':main()
