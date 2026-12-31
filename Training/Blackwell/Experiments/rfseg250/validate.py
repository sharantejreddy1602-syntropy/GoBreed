"""Original-size mask scoring and cold reload of the selected GoBreed checkpoint."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import *
def launch():
    assert Path.cwd()==R and Path(sys.prefix)==R/'.venv'
    assert sys.argv[1]=='native'
    print(check_idle(),flush=True)
    for folder in (O,C):secure(folder).mkdir(exist_ok=True,mode=0o700)
    tmp=secure(R/'.cache'/TAG)
    tmp.mkdir(exist_ok=True,mode=0o700)
    env=dict(os.environ,HOME=str(R/'.cache/seg50'),XDG_CONFIG_HOME=str(R/'.cache/seg50/config'),
             XDG_CACHE_HOME=str(tmp),TMPDIR=str(tmp),TRITON_CACHE_DIR=str(tmp/'triton'),
             TORCHINDUCTOR_CACHE_DIR=str(tmp/'inductor'),CUDA_CACHE_PATH=str(tmp/'cuda'),
             VIRTUAL_ENV=str(V),PATH=str(V/'bin')+':'+os.environ['PATH'],HF_HUB_OFFLINE='1',
             TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',OMP_NUM_THREADS='3',
             HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',RFDETR_NO_TELEMETRY='1',
             NO_ALBUMENTATIONS_UPDATE='1',CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',
             PYTHONHASHSEED='42',WANDB_MODE='disabled')
    log=secure(O/(sys.argv[1]+'-'+datetime.now(timezone.utc).strftime('%H%M%S')+'.log'))
    with log.open('xb') as h:
        proc=subprocess.Popen([str(V/'bin/python'),'-I','-B','-u',str(E/'validate.py'),sys.argv[1],'child'],
              cwd=W.parent,stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    print('Started',sys.argv[1],proc.pid,log.name,flush=True)

def run(guard):
    import cv2,torch,numpy as np
    from torch.nn import functional as F
    from fit import matrices,csvout
    from metrics import metrics
    from predict_cattle import load_model,preprocess,predict
    import zipfile
    init()
    summary=json.loads(secure(O/'summary.json').read_bytes())
    assert sha(C/'best.safetensors')==summary['checkpoint']['sha256']
    print(now(),'original image resolution comparison on 50 internal validation photos',flush=True)
    basenet,_=make()
    net=load_model(C/'best.safetensors','cuda')
    folds=[r for r in csv.DictReader((E/'folds.csv').open()) if r['fold']=='validation']
    assert len(folds)==50
    buf=io.BytesIO()
    result={}
    export=[]
    rows_all={}
    with torch.inference_mode(),zipfile.ZipFile(Z) as z,zipfile.ZipFile(buf,'w') as actual:
        def raw(k):return z.read('GoBreed-Reviewed250/'+k)
        def read(k):return list(csv.DictReader(io.StringIO(raw(k).decode())))
        photo=read('photos.csv')
        masks=read('masks.csv')
        allrec={}
        for mode,model,channel in [('pretrained',basenet,21),('selected',net,0)]:
            rec=[]
            for pos,entry in enumerate(folds):
                guard.check()
                i=int(entry['image_id'])
                p=photo[i-1]
                assert p['split']=='train' and p['sha256']==entry['sha256']
                bgr=cv2.imdecode(np.frombuffer(raw(p['file']),np.uint8),1)
                gt=[];warnings=[]
                for a in masks:
                    if int(a['image_id'])==i:
                        gt.append(cv2.imdecode(np.frombuffer(raw(a['file']),np.uint8),0)>0)
                        warnings.append(bool(a['caution']))
                gt=torch.from_numpy(np.stack(gt)).cuda()
                out=model(preprocess(bgr,'cuda'))
                scores,ids=out['pred_logits'][0,:,channel].sigmoid().topk(100)
                ranked=out['pred_masks'][0].index_select(0,ids)
                size=bgr.shape[:2]
                chunk=min(100,max(4,int(37_000_000/(size[0]*size[1]))))
                ious=torch.cat([matrices(q,gt) for q in ranked.split(chunk)])
                rec.append(dict(image_id=i,source_breed=entry['source_breed'],scores=scores.tolist(),
                         iou=ious.tolist(),cautions=warnings))
                keep=int((scores>=.5).sum())
                direct=predict(net,bgr) if mode=='selected' else None
                results=[]
                for j in range(keep):
                    m=F.interpolate(ranked[j][None,None].float(),size,mode='bilinear',align_corners=False)[0,0]>0
                    arr=m.cpu().numpy()
                    if not arr.any():continue
                    if direct is not None:
                        assert np.array_equal(arr,direct[len(results)]['mask']) and abs(direct[len(results)]['score']-float(scores[j]))<1e-6
                    name=f'{mode}/{i:03d}-{j+1:02d}.png'
                    ok,enc=cv2.imencode('.png',arr.astype('uint8')*255,[cv2.IMWRITE_PNG_COMPRESSION,4])
                    assert ok
                    actual.writestr(name,enc.tobytes())
                    results.append(dict(file=name,score=float(scores[j]),area=int(arr.sum())))
                if direct is not None:assert len(direct)==len(results)
                export.append(dict(image_id=i,model=mode,predictions=results))
            result[mode],rows_all[mode]=metrics(rec)
            assert result[mode]['instances']==137
            allrec[mode]=rec
            print(now(),mode,{k:result[mode][k] for k in ['mask_ap','ap50','tp','fp','fn','recall','precision']},flush=True)
        actual.writestr('predictions.json',json.dumps(export,allow_nan=False))
    assert len(export)==100
    comp=[]
    for a,b in zip(rows_all['pretrained'],rows_all['selected']):
        assert (a['image_id'],a['targets'])==(b['image_id'],b['targets'])
        comp.append(dict(image_id=a['image_id'],source_breed=a['source_breed'],targets=a['targets'],
            baseline_matched=a['matches'],selected_matched=b['matches'],baseline_extra=a['extra'],
            selected_extra=b['extra'],baseline_iou_per_target=a['iou_sum']/a['targets'],
            selected_iou_per_target=b['iou_sum']/b['targets']))
    put(O/'validation_masks.zip',buf.getvalue())
    put(O/'native_pairs.json',json.dumps(allrec,allow_nan=False,separators=(',',':')))
    csvout(O/'native_comparison.csv',comp)
    guard.check(poll=True)
    savej(O/'native.json',dict(mode='native resolution',validation_only=True,train_pool_only=True,
          training_epoch=summary['best_epoch'],checkpoint_sha=sha(C/'best.safetensors'),verified_predictions=50,
          image_count=50,gt_count=137,saved_mask_sha=sha(O/'validation_masks.zip'),completed=now(),**result))
    print(now(),'COMPLETE native',guard.samples,flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['native']:launch()
    elif sys.argv[1:]==['native','child']:
        os.nice(8)
        with secure(R/'.tmp/experiment21-benchmark.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with Watch() as guard:run(guard)
    else:raise ValueError()
