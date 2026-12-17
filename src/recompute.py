"""Build and audit tables from the measured records without using any previous tables."""
from stat_common import *
import argparse,tempfile

def build(destination):
    from rebuild_data import verify_manifest
    from test_protocol import small_tests
    from check_detections import run as verify_detections
    from accuracy_tables import make_tables
    from timing_tables import run as times
    from node_tables import summarize as nodes
    from lineage import make as registry
    from score_tables import make as score_checks
    from tie_tables import make as tie_checks
    from recall_tables import make as recall_checks
    from partition_checks import make as partitions
    from overlap_audit import make as coordinates
    from validate_tables import Audit
    small_tests()
    for ds in ('belt','neu'):verify_manifest(ds)
    partitions(destination)
    verify_detections(ROOT)
    make_tables(ROOT,destination)
    times(destination)
    nodes(destination)
    score_checks(destination)
    tie_checks(destination)
    recall_checks(destination)
    coordinates(destination)
    registry(destination)
    report=Audit(destination).audit()
    print('Independent audit',report,flush=True)
    return report

def compare(actual,expected):
    observed={p.name:p for p in actual.glob('*.csv')}
    target={p.name:p for p in expected.glob('*.csv')}
    require(set(observed)==set(target) and observed,'table inventory',sorted(set(observed)^set(target)))
    same=0;cells=0;largest=0.
    for name in sorted(observed):
        a=observed[name];b=target[name]
        if sha(a)==sha(b):same+=1
        left=read(a);right=read(b)
        require(left and len(left)==len(right) and list(left[0])==list(right[0]),'shape',name)
        for i,(u,v) in enumerate(zip(left,right)):
            for k in u:
                cells+=1
                if u[k]!=v[k]:
                    if k in ('group','id','image_id','scope','cls','name','model','phase','mode','split','reference','node','op','class_set') or 'sha256' in k:
                        raise ValueError(('text mismatch',name,i,k))
                    try:x,y=float(u[k]),float(v[k])
                    except ValueError:raise ValueError(('text mismatch',name,i,k,u[k],v[k]))
                    largest=max(largest,abs(x-y))
                    require(math.isclose(x,y,abs_tol=1.e-11,rel_tol=1.e-12),'mismatch',name,i,k,u[k],v[k])
    return dict(tables=len(observed),byte_identical=same,compared_cells=cells,max_abs_delta=largest)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,help='write tables to this directory')
    ap.add_argument('--check',action='store_true',help='also compare to the supplied tables')
    ap.add_argument('--receipt',type=Path)
    args=ap.parse_args()
    with tempfile.TemporaryDirectory(prefix='rk3566-') as tmp:
        target=args.out.resolve() if args.out else Path(tmp)
        target.mkdir(exist_ok=True,parents=True)
        if args.check:require(target!=(ROOT/'results').resolve(),'independent path required for comparison')
        doc=build(target)
        if args.check:
            doc.update(compare(target,ROOT/'results'))
        if args.receipt:dump(args.receipt,doc)
        print(json.dumps(doc,indent=2))
if __name__=='__main__':main()
