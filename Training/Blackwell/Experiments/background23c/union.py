"""Generate exclusion masks for this background audit only, with both frozen segmenters."""
import sys,os,time,json,io,hashlib,fcntl,subprocess
from pathlib import Path as P
from collections import Counter
os.nice(10)
os.umask(0o077)
root=P('/home/user/codex-gpu/projects/GoBreed')
assert P.cwd()==root/'Models/segmentation50' and P(sys.prefix)==root/'.venv-seg50'
assert subprocess.check_output(['hostname']).strip()==b'user-gpu' and __debug__
sys.path[:0]=[str(root/'Experiments'/s) for s in ['approach_b_tuned','segmentation50']]
import benchmark_v2 as bench
from segment import tuned_loader
import mask_io as m
import torch,numpy as np,cv2
from PIL import Image
tag='approach-b-tuned-s42-20261229T204039Z'
seg=root/'Results'/tag
base=root/'Results'/'background23c-20261230T114324Z'
dest=base/'exclusion'
def store(path,obj):
    assert path.resolve()==path and path.parent==dest
    with path.open('xb') as f:f.write(obj)
    return hashlib.sha256(obj).hexdigest()
def run():
    bench.check_idle()
    assert m.sha(seg/'masks.csv')=='cd3e803237a6b0126e8b4cc58ef241f17d22fb22a70bc74177fde000c5843884'
    assert m.sha(m.SPLIT/'manifest.csv')=='42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4'
    assert m.sha(m.TUNED)==m.TUNED_SHA and bench.SIDE==768
    for name in ['rf','yolo']:
        assert m.sha(bench.W/bench.SPECS[name][1])==bench.SPECS[name][2]
    assert base.resolve()==base and dest.resolve()==dest
    base.mkdir(exist_ok=True,mode=0o700)
    dest.mkdir(exist_ok=True,mode=0o700)
    assert not (dest/'checked.json').exists()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    manifest=[r for r in m.table(m.SPLIT/'manifest.csv') if r['split']=='val']
    keys={r['sha256']:r for r in m.table(seg/'masks.csv') if r['split']=='val'}
    assert len(manifest)==len(keys)==605
    # This process alone lowers the detection threshold for the background exclusion pass.
    bench.SCORE=.20
    records={}
    with bench.Watch() as guard,torch.no_grad():
        torch.cuda.set_per_process_memory_fraction(.20,0)
        guard.check(poll=True)
        rf,_=tuned_loader(bench)
        yolo,_=bench.loader('yolo')
        print(bench.now(),'Models loaded',flush=True)
        for j,r in enumerate(manifest,1):
            guard.check()
            key=r['sha256']
            meta=keys[key]
            assert meta['relative_path']==r['relative_path'] and r['split']=='val'
            im=m.open_photo(m.SPLIT,r,{key:int(meta['clockwise'])})
            union=np.zeros((im.height,im.width),dtype=np.uint8)
            if meta['method']!='miss':
                p=seg/'masks'/meta['file']
                assert p.resolve()==p and p.name==key+'.png' and m.sha(p)==meta['mask_sha256']
                with Image.open(p) as mask:union[np.asarray(mask)>0]=255
            n=[]; opt=[]
            for k,fn in [('rf',rf),('yolo',yolo)]:
                rr=fn(im)
                bench.check_result(rr,im,k)
                boxes,scores,ids,names,masks=rr
                count=0
                for i,l in enumerate(ids):
                    if int(l)!=bench.SPECS[k][4]:continue
                    arr=masks[i]>0
                    if not arr.any():continue
                    count+=1
                    union[arr]=255
                    if meta['method']=='miss':
                        opt.append((int(arr.sum()),float(scores[i]),k,arr))
                n.append(count)
            def png(a,name):
                ok,s=cv2.imencode('.png',a,[cv2.IMWRITE_PNG_COMPRESSION,4])
                assert ok
                file=dest/name
                if file.exists():
                    assert file.resolve()==file and m.sha(file)==hashlib.sha256(s.tobytes()).hexdigest()
                    return m.sha(file)
                return store(file,s.tobytes())
            info=dict(relative_path=r['relative_path'],union_pixels=int(np.count_nonzero(union)),rf=n[0],yolo=n[1],union_sha=png(union,key+'.png'))
            if opt:
                area,sc,k,a=max(opt,key=lambda q:q[:2])
                info.update(secondary_pixels=area,secondary_score=sc,secondary_model=k,secondary_sha=png(a.astype(np.uint8)*255,key+'_candidate.png'))
            records[key]=info
            if j%100==0 or j==605:print(bench.now(),'checked',j,flush=True)
        guard.check(poll=True)
    assert len(records)==605 and set(records)==set(keys)
    check=dict(status='PASS',test_images_used=0,minimum_score=bench.SCORE,weights=m.TUNED_SHA,records=records,watch_samples=guard.samples)
    store(dest/'checked.json',json.dumps(check,sort_keys=True).encode())
    print('PASS',sum('secondary_sha' in w for w in records.values()),'recovered candidates',flush=True)
with (root/'.tmp/experiment21-benchmark.lock').open('rb') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()
