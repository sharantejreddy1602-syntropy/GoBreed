"""Reproduce the GoBreed 50-photo benchmark from the project root, only on an idle GPU."""
import sys,os,hashlib,subprocess,json
from pathlib import Path as P
os.umask(0o077)
os.nice(10)
r=P.cwd()
assert r==P('/home/user/codex-gpu/projects/GoBreed')
e=r/'Experiments/segmentation50'
m=r/'Models/segmentation50'
v=r/'.venv-seg50'
sp=v/'lib/python3.14/site-packages'
py=v/'bin/python'
assert all(z.resolve()==z for z in [e,m,v,sp])
m.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def keep(p,data):
 if type(data)==str:data=data.encode('utf-8')
 assert p.resolve()==p and p.is_relative_to(r)
 if not p.exists():
  with p.open('xb') as f:f.write(data)
 assert p.read_bytes()==data,p
def launch(*args,**kw):return subprocess.run([str(py),'-I','-B','-u',*args],check=True,cwd=m,**kw)
os.environ.update(PATH=str(v/'bin')+':'+os.environ['PATH'],VIRTUAL_ENV=str(v),HOME=str(r/'.cache/seg50'),XDG_CONFIG_HOME=str(r/'.cache/seg50/config'),YOLO_CONFIG_DIR=str(r/'.cache/seg50/ultralytics'),YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',RFDETR_NO_TELEMETRY='1',DO_NOT_TRACK='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
P(os.environ['HOME']).mkdir(exist_ok=True)

expected="15642837e3bf479a6a6e9f018657c1b73cdbeaae44b5894bfd85df00c63cd9ca"
samplehash="cf31d14d2258ea6e6dad530c4b8190633bf240dce8930fce0bfa7b82ae1163ce"
src=(e/'benchmark_v2.py').read_text(encoding="utf-8")

from datetime import datetime,timezone
import time
compile(src,'benchmark_v2.py','exec')

assert sha(e/'benchmark_v2.py')==expected
assert sha(e/'review-sample.csv')==samplehash
os.environ.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',ULTRALYTICS_OFFLINE='true',YOLO_VERBOSE='false',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
sys.path.insert(0,str(r/'Experiments/experiment22'))
from shared_gpu import check_idle
before=subprocess.check_output([str(r/'.venv/bin/python'),'-I','-m','pip','freeze','--all'])
print('GPU idle',check_idle())
key='seg50-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out=r/'Results'/key
out.mkdir()
keep(out/'packages.txt',subprocess.check_output([str(py),'-I','-m','pip','freeze','--all']))
print('Run',key,flush=True)
for model in ['yolo','rf']:
 check_idle()
 log=out/(model+'.log')
 with log.open('xb') as h:
  p=subprocess.run([str(py),'-I','-B','-u',str(e/'benchmark_v2.py'),model,key],cwd=m,stdout=h,stderr=subprocess.STDOUT)
 print(log.read_text()[-1250:],flush=True)
 p.check_returncode()
 time.sleep(2)
print('Exit',check_idle())
assert subprocess.check_output([str(r/'.venv/bin/python'),'-I','-m','pip','freeze','--all'])==before
print('COMPLETE',key,flush=True)
