"""Contract tests. Fixtures are in memory or from the explicitly separate local pilot."""
from stat_common import *
from metrics import unit_tests,readboxes,load_split
from accuracy_tables import curve
from timing_tables import replay,call_measure
from tempfile import TemporaryDirectory

def expect_fail(func,*args):
    try:func(*args)
    except (ValueError,FileNotFoundError,AssertionError):return
    raise AssertionError('invalid input accepted')

def small_tests():
    require(unit_tests(),'metric tests')
    require(curve([],4,0)==(None,None,None) and curve([],0,1)==(0.,0.,0.),'support')
    require(almost(curve([1],1,1)[0],.995) and almost(curve([1],1,1,True)[0],1.),'sentinels')
    expect_fail(curve,[0,1],5,3)
    expect_fail(curve,[2,2],5,3)
    with TemporaryDirectory() as tmp:
        out=Path(tmp)
        bad=out/'x.txt'
        for s in ['4 0.4 0.5 0.5 0.1 0.1','0 0.0009 0.5 0.5 0.1 0.1','0 0.3 0.1 0.1 0.9 0.9','0 nan 0.5 0.5 0.1 0.1','0 0.3 0.5 0.5 0.1 0.1\n'*129]:
            bad.write_text(s)
            expect_fail(readboxes,bad,4,True)
        bad.write_text('')
        require(readboxes(bad,4,True).shape==(0,6),'zero predictions')
        expect_fail(load_split,ROOT,'belt','test',out)
        bad.unlink()
        expect_fail(load_split,ROOT,'belt','test',out)
    specs=matrix()
    require(len(specs)==len(set(x['id'] for x in specs))==244,'unique runs')
    order=read(ROOT/'data/belt/order_test.csv')
    n=len(order)
    targets=[Path(r['image']).stem+'.txt' for r in order]
    require(n==222==len(set(targets)),'unique file names')
    arrivals=[(i,targets[i%n]) for i in range(1800)]
    require(len(set(arrivals))==1800 and arrivals[n]==(n,targets[0]) and arrivals[n-1][1]==targets[-1] and arrivals[-1][1]==targets[(1800-1)%n],'cycling')
    sources={(r['model'],r['mode'],r['split']) for r in specs if r['phase'] in ('predict','check')}
    require(all((r['model'],r['mode'],r['split']) in sources for r in specs if r['phase'] not in ('call','micro')),'hash references')
    replay_specs=[r for r in specs if r['phase']=='stream']
    require(len(replay_specs)==78 and sum(int(r['count']) for r in replay_specs)==28080,'planned replay')
    print('Unit and contract tests passed')
def pilot():
    directory=ROOT/'smoke/v1/board/pilot01'
    for policy in ['fifo','latest']:
        r=read(directory/policy/'frames.csv')
        require(len(r)==20 and r[0]['image']==r[8]['image']==r[16]['image'] and r[-1]['image']==r[3]['image'],'pilot order')
        cfg=dict(id='pilot',phase='stream',model='belt_M_H6',mode='u8_nhwc',split='train',hz='20',duration='1',policy=policy,count='20',rep='1')
        x=replay(cfg,r,None)
        require(x['arrivals']==20==x['completed']+x['replaced'],'pilot counts')
        expect_fail(replay,cfg,r[:-1],None)
        r[-1]['seq']='0'
        expect_fail(replay,cfg,r,None)
        print(policy,'pilot accounted',x['arrivals'])
    for phase in ['call','micro']:
        rr=read(directory/phase/'calls.csv')
        cfg.update(read_json(directory/phase/'summary.json'))
        cfg.update(phase=phase,count=str(len(rr)),warm='0' if phase=='micro' else '2')
        result=call_measure(cfg,rr)
        require(result.get('calls',result.get('stable_n'))==len(rr)-(phase=='micro'),'pilot calls')
    print('Pilot records verified in isolation')
if __name__=='__main__':
    small_tests()
    import sys
    if '--pilot' in sys.argv:pilot()
