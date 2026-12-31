"""Matched GoBreed COCO whole-cattle mask benchmark. No updates to model weights."""
import os,sys,csv,hashlib,io,json,time,random,statistics,subprocess,fcntl
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import version
import numpy as np
from PIL import Image
import cv2
import torch
E=Path(__file__).resolve().parent
ROOT=E.parents[1]
assert ROOT==Path('/home/user/codex-gpu/projects/GoBreed') and E.name=='segmentation50'
assert Path(sys.prefix)==ROOT/'.venv-seg50'
sys.path.insert(0,str(ROOT/'Experiments/experiment22'))
from shared_gpu import Watch,check_idle
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def write(f,obj):
    with f.open('x') as h:json.dump(obj,h,allow_nan=False,indent=2)
def check_data():
    csvpath=E/'review-sample.csv'
    assert sha(csvpath)=='cf31d14d2258ea6e6dad530c4b8190633bf240dce8930fce0bfa7b82ae1163ce'
    assert sha(ROOT/'Experiments/experiment22/shared_gpu.py')=='33a48b01b983e285df24da9a4603707df66b839f8e2b4772ace3d2157b0faf0e'
    base=ROOT/'Dataset/Working Split'
    assert sha(base/'manifest.csv')=='42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4'
    selection=list(csv.DictReader(csvpath.open(encoding='utf-8-sig')))
    assert len(selection)==len({v['split_group'] for v in selection})==50
    images={}
    for i,v in enumerate(selection,1):
        p=base/v['relative_path']
        assert p.resolve()==p and p.is_relative_to(base/'train') and v['split']=='train' and v['clockwise_degrees']=='0'
        assert int(v['review_index'])==i and sha(p)==v['sha256']
        with Image.open(p) as im:
            assert im.getexif().get(274,1)==1
            images[i]=im.convert('RGB')
    return selection,images

W=ROOT/'Models/segmentation50'
SPECS={
 'yolo':('YOLO26x-seg','yolo26x-seg.pt','92b3de0065766a17180d6219858717dc9d03cdce8a3ca9576c97fd75aabb64f3','https://huggingface.co/Ultralytics/YOLO26/resolve/070ac3c51435984d992ba92eb3f234daf4e4500d/yolo26x-seg.pt',19),
 'rf':('RF-DETR Seg 2XL','rf-detr-seg-xxlarge.pt','f6e06ac5ebafd3f9f6f01c55a7f53b8785a1697037063a6adeb737c4c6ce4838','https://repo.roboflow.com/rfdetr/rf-detr-seg-2xl-ft.pth',21)}
SIDE=768
SCORE=0.50
REPS=5
def loader(k):
    weight=W/SPECS[k][1]
    assert sha(weight)==SPECS[k][2]
    if k=='yolo':
        from ultralytics import YOLO
        mdl=YOLO(str(weight),task='segment')
        assert mdl.task=='segment' and mdl.names[19]=='cow'
        def predict(im):
            a=mdl.predict(im,device=0,imgsz=SIDE,rect=False,retina_masks=True,conf=SCORE,save=False,verbose=False)[0]
            boxes=a.boxes.data.detach().cpu().numpy()
            masks=None if a.masks is None else a.masks.data.detach().cpu().numpy()
            return boxes[:,:4],boxes[:,4],boxes[:,5].astype(int),[a.names[int(z)] for z in boxes[:,5]],masks
        def params():return mdl.predictor.model.model.parameters()
    else:
        from rfdetr import RFDETRSeg2XLarge
        mdl=RFDETRSeg2XLarge(device='cuda',pretrain_weights=str(weight))
        assert mdl.model_config.resolution==SIDE and mdl.model_config.segmentation_head
        def predict(im):
            b=mdl.predict(im,threshold=SCORE,include_source_image=False)
            return b.xyxy,b.confidence,b.class_id,b.data.get('class_name',[]),b.mask
        def params():return mdl.model.model.parameters()
    return predict,params
def check_result(r,im,k):
    boxes,conf,ids,names,arr=r
    assert len(boxes)==len(conf)==len(ids)==len(names)
    if len(boxes)==0:return
    assert arr.shape==(len(conf),im.height,im.width),(arr.shape,im.size)
    assert np.isfinite(boxes).all() and np.all(conf>=SCORE-1e-6) and np.all(conf<=1.0)
    assert all((int(idx)==SPECS[k][4])==(str(name)=='cow') for idx,name in zip(ids,names))
def encode(out,im,k,i,r):
    check_result(r,im,k)
    boxes,conf,ids,names,arr=r
    detections=[]
    for n,(box,sc,idx,name) in enumerate(zip(boxes,conf,ids,names)):
        det=dict(id=n,xyxy=box.tolist(),score=float(sc),category_id=int(idx),label=str(name))
        if name=='cow':
            b=np.ascontiguousarray(arr[n]>0,dtype=np.uint8)
            pixels=int(b.sum())
            rel=f'{k}-{i:02d}-{n}.png'
            ok,png=cv2.imencode('.png',b*255,[cv2.IMWRITE_PNG_COMPRESSION,3])
            assert ok
            with (out/rel).open('xb') as f:f.write(png.tobytes())
            det.update(mask=rel,pixels=pixels,sha256=sha(out/rel))
        detections.append(det)
    cows=[d for d in detections if d.get('pixels',0)>0]
    primary=max(cows,key=lambda d:(d['pixels'],d['score']),default={}).get('id')
    return dict(id=i,size=list(im.size),detections=detections,cows=len(cows),primary=primary)

def run(k,name):
    assert name.startswith('seg50-') and name.isalnum()==False and '/' not in name and '..' not in name
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    root=ROOT/'Results'/name
    assert root.resolve()==root and root.is_dir()
    out=root/k
    rows,images=check_data()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    warm=[30,3,16,42,1,31,14,50,12,34,6,19]
    times={i:[] for i in images}
    starts=now()
    with Watch() as watch,torch.inference_mode():
        assert torch.cuda.device_count()==1 and 'Blackwell' in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(0.20,0)
        watch.check(poll=True)
        pred,params=loader(k)
        for i in warm:
            watch.check()
            a=pred(images[i]);check_result(a,images[i],k)
            del a
        ps=list(params())
        assert ps and all(p.is_cuda and p.dtype==torch.float32 for p in ps if p.is_floating_point())
        nparams=sum(p.numel() for p in ps)
        print(now(),k,'warmup passed. GPU FP32, parameters',nparams,flush=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        idle_alloc=torch.cuda.memory_allocated()
        orders=[]
        trials={}
        for rep in range(REPS):
            watch.check(poll=True)
            sequence=list(images)
            random.Random(4200+rep).shuffle(sequence)
            orders.append(sequence)
            for i in sequence:
                watch.check()
                im=images[i]
                torch.cuda.synchronize()
                t=time.perf_counter_ns()
                a=pred(im)
                torch.cuda.synchronize()
                dt=(time.perf_counter_ns()-t)*1e-6
                times[i].append(dt)
                check_result(a,im,k)
                sig=tuple(int(z) for z in a[2])
                if rep==0:trials[i]=[sig]
                else:trials[i].append(sig)
                del a
            print(now(),k,'pass',rep+1,'mean ms',round(statistics.mean(t[-1] for t in times.values()),3),flush=True)
        peak_alloc=torch.cuda.max_memory_allocated()
        peak_reserved=torch.cuda.max_memory_reserved()
        assert peak_alloc>0 and peak_reserved<20*1024**3
        watch.check(poll=True)
        out.mkdir()
        items=[]
        for i,im in images.items():
            watch.check()
            a=pred(im)
            entry=encode(out,im,k,i,a)
            entry.update(image_sha256=rows[i-1]['sha256'],breed=rows[i-1]['breed'],times_ms=times[i],
                         repeat_ids_equal=all(sig==tuple(int(z) for z in a[2]) for sig in trials[i]))
            items.append(entry)
            del a
        watch.check(poll=True)
        gpu=watch.start
        mon=watch.samples
    timesall=sum(times.values(),[])
    assert len(timesall)==50*REPS and all(dt>0 for dt in timesall)
    summary=dict(mean_ms=statistics.mean(timesall),median_ms=statistics.median(timesall),p95_ms=float(np.percentile(timesall,95)),
      fps=1000/statistics.mean(timesall),peak_allocated_MiB=peak_alloc/(1024**2),peak_reserved_MiB=peak_reserved/(1024**2),
      allocated_after_warmup_MiB=idle_alloc/(1024**2),cow_images=sum(a['cows']>0 for a in items),
      cow_masks=sum(a['cows'] for a in items),multi=sum(a['cows']>1 for a in items),stable_ids=sum(a['repeat_ids_equal'] for a in items))
    rec=dict(status='PASS',run=name,key=k,model=SPECS[k][0],file=SPECS[k][1],weight_sha256=SPECS[k][2],source=SPECS[k][3],cow_id=SPECS[k][4],
        params_inference=nparams,dtype='fp32',resolution=SIDE,batch=1,threshold=SCORE,reps=REPS,warmup=warm,orders=orders,
        started=starts,finished=now(),gpu=gpu,monitor_checks=mon,other_job_seen=False,summary=summary,items=items,
        torch=str(torch.__version__),cuda=torch.version.cuda,ultralytics=version('ultralytics'),rfdetr=version('rfdetr'),
        script_sha256=sha(Path(__file__)),sample_sha256=sha(E/'review-sample.csv'),validation_used=0,test_used=0)
    write(out/'metrics.json',rec)
    print(now(),k,'VERIFIED',summary,flush=True)
if __name__=='__main__':
    os.umask(0o077)
    with (ROOT/'.tmp'/'experiment21-benchmark.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_idle()
        run(*sys.argv[1:])
