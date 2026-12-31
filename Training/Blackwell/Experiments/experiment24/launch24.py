"""Run two independent GoBreed classifiers serially with private outputs."""
import sys,os,subprocess,time,re,json,shutil
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
os.umask(0o077)
stamp=sys.argv[1]
letters=sys.argv[2] if len(sys.argv)>2 else 'ab'
assert root==Path.cwd()==Path('/home/user/codex-gpu/projects/GoBreed') and Path(sys.prefix)==root/'.venv'
assert letters in ('a','b','ab') and re.fullmatch(r'[0-9]{8}T[0-9]{6}Z',stamp)
assert shutil.disk_usage(root).free>2**31
sys.path.insert(0,str(root/'Experiments/dinov2_reg_large_4164'))
from shared_gpu import check_idle
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1',PYTHONDONTWRITEBYTECODE='1',
         NUMEXPR_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
for letter in letters:
    ident='experiment24'+letter+'-s42-'+stamp
    log=root/'Logs'/(ident+'.log')
    out=root/'Results'/ident
    weights=root/'Checkpoints'/ident
    for path in [out,weights,log]:
        assert path.resolve()==path and not path.exists()
    print(ident,check_idle(),flush=True)
    with log.open('xb') as f:
        task=subprocess.run([sys.executable,'-I','-B','-u',str(here/'train24.py'),ident],
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,env=env)
    if task.returncode:
        print(log.read_text(errors='replace')[-1500:],flush=True)
        task.check_returncode()
    result=json.loads((out/'verified.json').read_bytes())
    assert result['status']=='PASS' and result['best_replayed'] and result['test_images_used']==0
    print('Verified',ident,result['best_epoch'],result['best_validation']['macro_f1'],flush=True)
    if letter!=letters[-1]:time.sleep(4)
print('COMPLETE',stamp,letters,flush=True)
