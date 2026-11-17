import subprocess,json,time
from pathlib import Path
R=Path(__file__).resolve().parent
for name,cmd in [('gate',['python3','gate_and_plan.py']),('micro',['python3','run_suite.py','micro']),('input_formal',['python3','run_suite.py','input_formal']),('streams',['python3','run_suite.py','streams']),('long_streams',['python3','run_suite.py','long_streams'])]:
 print('PHASE_START',name,time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),flush=True)
 with (R/(name+'_console.log')).open('x') as f:
  p=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT)
 if p.returncode:raise RuntimeError(name+' failed; inspect its log; later phases not run')
 print('PHASE_DONE',name,flush=True)
(R/'ALL_COMPLETE').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
