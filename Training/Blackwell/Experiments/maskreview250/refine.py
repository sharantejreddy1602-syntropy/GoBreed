"""SAM 2.1 image and object-scale verification, training files only. No weight updates."""
from pathlib import Path
import os,sys,subprocess,hashlib,json,time,fcntl,zipfile,io,random
from collections import Counter
from datetime import datetime,timezone
E=Path(__file__).resolve().parent
ROOT=E.parents[1]
assert ROOT==Path('/home/user/codex-gpu/projects/GoBreed') and E.name=='maskreview250'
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
R=ROOT/'Results/maskreview250-20261229'
PILOT=ROOT/'Experiments/segmentation50/review-sample.csv'
assert sha(A/'mask_io.py')=='047a8a6dc683a0300b18522231436b3647b06a49689bf93c2b8a4e40155eaf50'
sys.path.insert(0,str(A))
import mask_io as m
m.project('approach-b-s42-20261229T112257Z')
assert sha(PILOT)=='cf31d14d2258ea6e6dad530c4b8190633bf240dce8930fce0bfa7b82ae1163ce'
sys.path[:0]=[str(m.BASE),str(m.BENCH)]
from shared_gpu import Watch,check_idle

tag=sys.argv[1]
assert tag in ('sam','follow','follow2')
def launch():
    assert Path.cwd()==ROOT and Path(sys.prefix)==ROOT/'.venv'
    print(check_idle())
    assert local(R).is_dir()
    env=dict(os.environ)
    env.update(PATH=str(V/'bin')+':'+env['PATH'],VIRTUAL_ENV=str(V),HOME=str(ROOT/'.cache/seg50'),
               XDG_CONFIG_HOME=str(ROOT/'.cache/seg50/config'),YOLO_CONFIG_DIR=str(ROOT/'.cache/seg50/ultralytics'),
               YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',ULTRALYTICS_OFFLINE='true',YOLO_VERBOSE='false',
               RFDETR_NO_TELEMETRY='1',CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1')
    with local(R/(tag+'.log')).open('xb') as log:
        proc=subprocess.Popen([str(V/'bin/python'),'-I','-B','-u',str(E/'refine.py'),tag,'infer'],cwd=local(W),
                            env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('Started training-split inference',proc.pid,R)


def core_points(mask,n,cv2,np):
    d=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    v=float(d.max())
    if not v:return []
    answer=[]
    x,y,w,h=cv2.boundingRect(mask.astype(np.uint8))
    for j in range(n):
        _,mx,_,pos=cv2.minMaxLoc(d)
        if mx<max(.5,.20*v):break
        answer.append([int(pos[0]),int(pos[1])])
        cv2.circle(d,pos,max(3,int(.20*max(w,h))),0,-1)
    return answer

def auto(mask,others,method,cv2,np):
    h,w=mask.shape
    x,y,a,b=cv2.boundingRect(mask.astype(np.uint8))
    dim=max(a,b)
    margin=max(2,int(dim*(.025 if method==0 else .06)))
    box=[max(x-margin,0),max(y-margin,0),min(w-1,x+a+margin),min(h-1,y+b+margin)]
    pad=max(24,int(dim*(.92 if method==0 else .24)))
    crop=[max(x-pad,0),max(y-pad,0),min(w,x+a+pad),min(h,y+b+pad)]
    core=(mask&~others)
    if core.sum()<mask.sum()*.5:core=mask
    yes=core_points(core,3 if method==0 else 5,cv2,np)
    other=(others & ~mask).astype(np.uint8)
    neg=np.zeros_like(other)
    l,t,r,d=box
    neg[t:d,l:r]=other[t:d,l:r]
    no=core_points(neg,2 if method==0 else 4,cv2,np)
    return crop,box,yes,no

def run():
    import torch,numpy as np,cv2
    from ultralytics import SAM
    assert Path.cwd()==W and Path(sys.prefix)==V
    assert sha(W/'sam2.1_l.pt')=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
    assert sha(R/'inputs.zip')=='d4cf46d22c46e848a95b020d3680bc7b5b03a6cf7245fefffc1a70d0ef28c026'
    z=zipfile.ZipFile(R/'inputs.zip')
    rec=json.loads(z.read('index.json'))
    train={r['sha256']:r for r in m.table(m.SPLIT/'manifest.csv') if r['split']=='train'}
    assert len(rec)==250 and len({x['sha256'] for x in rec})==250 and all(r['sha256'] in train for r in rec)
    assert sum(len(r['originals']) for r in rec[:200])==503 and sum(r['flagged'] for r in rec)==19
    prompts=[] if tag=='sam' else json.loads(local(R/(tag+'-prompts.json')).read_bytes())
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    start=now()
    with Watch() as guard,torch.no_grad():
        assert torch.cuda.device_count()==1 and 'Blackwell' in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(.18,0)
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        guard.check(poll=True)
        network=SAM('sam2.1_l.pt')
        log={}
        path=local(R/(tag+'.zip'))
        with zipfile.ZipFile(path,'x') as out:
            def predict(name,im,crop,box,yes,no):
                guard.check()
                x0,y0,x1,y1=crop
                hh,ww=im.shape[:2]
                tile=im[y0:y1,x0:x1].copy()
                assert 0<=x0<x1<=ww and 0<=y0<y1<=hh and yes and name not in log
                pts=[[x-x0,y-y0] for x,y in yes+no]
                assert all(0<=x<x1-x0 and 0<=y<y1-y0 for x,y in pts)
                bb=[box[0]-x0,box[1]-y0,box[2]-x0,box[3]-y0]
                result=network.predict(tile,device=0,bboxes=[bb],points=[pts],labels=[[1]*len(yes)+[0]*len(no)],
                                        save=False,imgsz=1024,verbose=False)[0]
                arr=np.zeros((hh,ww),dtype=np.uint8)
                if result.masks is not None and len(result.masks):
                    assert tuple(result.masks.data.shape)==(1,y1-y0,x1-x0)
                    arr[y0:y1,x0:x1]=(result.masks.data[0].cpu().numpy()>0).astype(np.uint8)
                ok,buf=cv2.imencode('.png',arr*255,[cv2.IMWRITE_PNG_COMPRESSION,3])
                assert ok
                raw=buf.tobytes()
                out.writestr(name+'.png',raw)
                log[name]=dict(crop=crop,box=box,positive=yes,negative=no,area=int(arr.sum()),
                          missing=sum(1 for x,y in yes if not arr[y,x]),spill=sum(1 for x,y in no if arr[y,x]),
                          sha=hashlib.sha256(raw).hexdigest())
            for r in rec:
                i=r['i']
                todo=[p for p in prompts if p['i']==i]
                if tag!='sam' and not todo:continue
                row=train[r['sha256']]
                assert row['relative_path']==r['relative_path']
                f=local(m.SPLIT/r['relative_path'])
                assert f.is_relative_to(m.SPLIT/'train') and sha(f)==r['sha256']
                im=cv2.imread(str(f))
                assert im.shape[:2]==(r['h'],r['w'])
                if tag=='sam':
                    allm=r['originals']+r['proposals']
                    def get(a):
                        raw=z.read(a['name']+'.png')
                        assert hashlib.sha256(raw).hexdigest()==a['sha']
                        return cv2.imdecode(np.frombuffer(raw,np.uint8),0)>0
                    masks=[get(a) for a in allm]
                    n=len(r['originals'])
                    counts=sum(a.astype(np.uint8) for a in masks[:n])
                    for j,a in enumerate(allm):
                        if i>200 and j<n:continue
                        mask=masks[j]
                        others=counts>mask.astype(np.uint8) if j<n else counts>0
                        for mode in [0,1]:
                            params=auto(mask,others,mode,cv2,np)
                            if params[2]:predict(a['name']+'-'+str(mode),im,*params)
                else:
                    for q in todo:predict(q['name'],im,q['crop'],q['box'],q['yes'],q['no'])
                if i==1 or i%10==0:print(now(),'photo',i,'masks',len(log),flush=True)
            out.writestr('log.json',json.dumps(log).encode())
        guard.check(poll=True)
        info=dict(run=tag,start=start,end=now(),model='SAM 2.1 Large',count=len(log),
                  weight_sha=sha(W/'sam2.1_l.pt'),code_sha=sha(E/'refine.py'),gpu=guard.start,
                  samples=guard.samples,peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
                  test_images_read=0,validation_images_read=0,sha=sha(path))
        text(R/(tag+'.json'),info)
        print(now(),'PASS',info,flush=True)

if __name__=='__main__':
    if len(sys.argv)==2:launch()
    elif sys.argv[2:]==['infer']:
        os.nice(10)
        with local(ROOT/'.tmp/experiment21-benchmark.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            check_idle()
            run()
    else:raise ValueError('arguments')
