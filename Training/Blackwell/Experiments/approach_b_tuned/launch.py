"""Run one Approach B stage with the existing project-local interpreters and caches."""
from pathlib import Path
import os,sys,subprocess,shutil
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mask_io as m
os.umask(0o077)
r=m.ROOT
stage=sys.argv[1]
runid=sys.argv[2] if len(sys.argv)>2 else 'approach-b-tuned-s42-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out=m.project(runid)
m.check(Path.cwd()==r and Path(sys.prefix)==r/'.venv' and shutil.disk_usage(r).free>2**30*2,'root or disk')
m.check(stage in ('segment','fit','compare'),'stage')
sys.path.insert(0,str(m.BASE))
from shared_gpu import check_idle
if stage!='compare':
    print(check_idle())
p=r/'.venv/bin/python'
cwd=r
env=os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
           OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1')
if stage=='segment':
    m.check(not out.exists(),'new run required')
    cwd=r/'Models/segmentation50'
    v=r/'.venv-seg50'
    p=v/'bin/python'
    env.update(PATH=str(v/'bin')+':'+env['PATH'],VIRTUAL_ENV=str(v),HOME=str(r/'.cache/seg50'),
               XDG_CONFIG_HOME=str(r/'.cache/seg50/config'),YOLO_CONFIG_DIR=str(r/'.cache/seg50/ultralytics'),
               YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',ULTRALYTICS_OFFLINE='true',YOLO_VERBOSE='false',
               RFDETR_NO_TELEMETRY='1')
else:
    m.check((out/'segmentation.json').is_file(),'await segmentation')
    if stage=='compare':
        m.check((out/'verified.json').is_file(),'await replay')
script=m.HERE/(stage+'.py')
log=r/'Logs'/(runid+'-'+stage+'.log')
m.check(log.parent.resolve()==log.parent and cwd.resolve()==cwd and script.resolve()==script,'project paths')
with log.open('xb') as stream:
    proc=subprocess.Popen([str(p),'-I','-B','-u',str(script),runid],cwd=cwd,env=env,
                          stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
print('Started',stage,runid,proc.pid,log,flush=True)
