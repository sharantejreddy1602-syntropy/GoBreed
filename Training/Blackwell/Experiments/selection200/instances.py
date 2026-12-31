"""GoBreed. Generate independent cattle mask proposals in the approved training partition."""
from pathlib import Path
import os,sys,subprocess,hashlib,json,time,fcntl,zipfile,io,random
from collections import Counter
from datetime import datetime,timezone
E=Path(__file__).resolve().parent
ROOT=E.parents[1]
assert ROOT==Path('/home/user/codex-gpu/projects/GoBreed') and E.name=='selection200'
assert sys.flags.isolated and not sys.flags.optimize
os.umask(0o077)
def local(p):
    assert p.is_relative_to(ROOT) and p.resolve()==p and '..' not in p.parts
    return p
def sha(p):return hashlib.sha256(local(p).read_bytes()).hexdigest()
def text(f,obj):
    with local(f).open('x') as h:json.dump(obj,h,ensure_ascii=True,allow_nan=False)
def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
V=ROOT/'.venv-seg50'
W=ROOT/'Models/segmentation50'
A=ROOT/'Experiments/approach_b'
R=ROOT/'Results/multi200-20261229'
PILOT=ROOT/'Experiments/segmentation50/review-sample.csv'
assert sha(A/'mask_io.py')=='047a8a6dc683a0300b18522231436b3647b06a49689bf93c2b8a4e40155eaf50'
sys.path.insert(0,str(A))
import mask_io as m
m.project('approach-b-s42-20261229T112257Z')
assert sha(PILOT)=='cf31d14d2258ea6e6dad530c4b8190633bf240dce8930fce0bfa7b82ae1163ce'
sys.path[:0]=[str(m.BASE),str(m.BENCH)]
from shared_gpu import Watch,check_idle

def launch():
    assert Path.cwd()==ROOT and Path(sys.prefix)==ROOT/'.venv'
    print(check_idle())
    local(R).mkdir(mode=0o700)
    env=dict(os.environ)
    env.update(PATH=str(V/'bin')+':'+env['PATH'],VIRTUAL_ENV=str(V),HOME=str(ROOT/'.cache/seg50'),
               XDG_CONFIG_HOME=str(ROOT/'.cache/seg50/config'),YOLO_CONFIG_DIR=str(ROOT/'.cache/seg50/ultralytics'),
               YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',ULTRALYTICS_OFFLINE='true',YOLO_VERBOSE='false',
               RFDETR_NO_TELEMETRY='1',CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1')
    with local(R/'inference.log').open('xb') as log:
        proc=subprocess.Popen([str(V/'bin/python'),'-I','-B','-u',str(E/'instances.py'),'infer'],cwd=local(W),
                            env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('Started training-split inference',proc.pid,R)

def run():
    import torch,numpy as np,cv2
    import benchmark_v2 as bench
    assert Path.cwd()==W and Path(sys.prefix)==V
    # Lower threshold only generates candidates for screening, never breed decisions.
    bench.SCORE=.30
    assert bench.SIDE==768
    pilot={x['sha256'] for x in m.table(PILOT)}
    train=[r for r in m.table(m.SPLIT/'manifest.csv') if r['split']=='train']
    allsha={r['sha256'] for r in train}
    assert len(allsha)==len(train)==2928 and len(pilot)==50 and pilot<=allsha
    eligible=[(i,r) for i,r in enumerate(train,1) if r['sha256'] not in pilot]
    assert len(eligible)==2878
    rot={r['source_sha256']:int(r['clockwise_degrees']) for r in m.table(m.PRE/'orientation.csv')}
    assert len(rot)==135
    for k in ('rf','yolo'):
        assert sha(W/bench.SPECS[k][1])==bench.SPECS[k][2]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    start=now()
    print(start,'Eligible photos',len(eligible),flush=True)
    with Watch() as guard,torch.no_grad():
        assert torch.cuda.device_count()==1 and 'Blackwell' in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(.20,0)
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        rec=dict(start=start,run=R.name,training_only=True,excluded_pilot=len(pilot),test=0,validation=0,
                 machine=guard.start,manifest=sha(m.SPLIT/'manifest.csv'),sources={p.name:sha(p) for p in
                  [E/'instances.py',A/'mask_io.py',m.BENCH/'benchmark_v2.py',PILOT,m.BASE/'shared_gpu.py']},
                 weights={k:bench.SPECS[k][2] for k in ('rf','yolo')},threshold=bench.SCORE,side=bench.SIDE)
        for k in ('rf','yolo'):
            guard.check(poll=True)
            pred,params=bench.loader(k)
            wrote=0
            multi=Counter()
            rows=[]
            path=local(R/(k+'.zip'))
            with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_STORED) as z:
                for j,(i,row) in enumerate(eligible,1):
                    guard.check()
                    assert row['split']=='train' and row['sha256'] not in pilot
                    im=m.open_photo(m.SPLIT,row,rot)
                    res=pred(im)
                    bench.check_result(res,im,k)
                    if j==1:
                        assert all(p.is_cuda and p.dtype==torch.float32 for p in params() if p.is_floating_point())
                    boxes,conf,ids,names,arr=res
                    cows=[]
                    for t,label in enumerate(ids):
                        if int(label)!=bench.SPECS[k][4]: continue
                        b=(arr[t]>0).astype('uint8')
                        area=int(b.sum())
                        if not area: continue
                        x,y,w,h=cv2.boundingRect(b)
                        name=f'{i:04d}-{k}-{t}.png'
                        ok,buf=cv2.imencode('.png',b*255,[cv2.IMWRITE_PNG_COMPRESSION,5])
                        assert ok
                        payload=buf.tobytes()
                        z.writestr(name,payload)
                        cows.append(dict(id=t,score=float(conf[t]),area=area,box=[x,y,w,h],file=name,
                            sha=hashlib.sha256(payload).hexdigest()))
                        wrote+=1
                    rows.append(dict(i=i,sha=row['sha256'],width=im.width,height=im.height,cows=cows))
                    if len(cows)>=2:
                        multi[row['breed']]+=1
                    del res,arr,im
                    if j%300==0 or j in (1,len(eligible)):
                        print(now(),k,j,wrote,'instances',dict(multi),flush=True)
                z.writestr('records.json',json.dumps(rows).encode())
            guard.check(poll=True)
            meta=dict(rows=len(rows),possible_multi=dict(multi),instances=wrote,size=path.stat().st_size,
                      sha256=sha(path),finished=now())
            text(R/(k+'.json'),meta)
            rec[k]=meta
            print(now(),k,'verified',meta,flush=True)
            del pred,params
        guard.check(poll=True)
        rec.update(finished=now(),samples=guard.samples,max_mib=round(torch.cuda.max_memory_allocated()/2**20,2))
        text(R/'inference.json',rec)
        print(now(),'COMPLETE',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1: launch()
    elif sys.argv[1:] == ['infer']:
        os.nice(10)
        with local(ROOT/'.tmp/experiment21-benchmark.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            check_idle()
            run()
    else:raise ValueError('arguments')
