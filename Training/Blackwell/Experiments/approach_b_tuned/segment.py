"""Generate new native-resolution masks from the locked training and validation photos."""
from pathlib import Path
import sys, os, json, csv, time, random, fcntl
from datetime import datetime, timezone
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mask_io as m

def tuned_loader(bench):
    # Keep the original PIL prediction pathway including FP32 resize, normalization,
    # decoding and native mask upsampling. Replace every learned tensor by strict load.
    import numpy as np
    sys.path.insert(0,str(m.RF_CODE))
    import predict_cattle
    from rfdetr import RFDETRSeg2XLarge
    wrapper=RFDETRSeg2XLarge(device='cuda',pretrain_weights=str(bench.W/bench.SPECS['rf'][1]))
    net=predict_cattle.load_model(m.TUNED,'cuda')
    m.check(net.class_embed.out_features==2 and not net.training,'cattle head')
    wrapper.model.model=net
    wrapper.model_config.num_classes=1
    wrapper.model.args.num_classes=1
    wrapper.model.class_names=['cow']
    m.check(wrapper.model_config.resolution==bench.SIDE==predict_cattle.SIDE and
            wrapper.model_config.segmentation_head,'RF settings')
    def predict(im):
        result=wrapper.predict(im,threshold=bench.SCORE,include_source_image=False)
        m.check(wrapper.model.model is net and not net.training,'wrong model')
        valid=result.class_id==0
        n=int(valid.sum())
        m.check(all(str(name)=='cow' for name in np.asarray(result.data.get('class_name',[]))[valid]),'cattle ID')
        return (result.xyxy[valid],result.confidence[valid],np.full(n,21,dtype=int),
                ['cow']*n,result.mask[valid] if n else None)
    return predict,net.parameters

def run(runid):
    from importlib.metadata import version
    out=m.project(runid)
    m.check(Path(sys.prefix)==m.ROOT/'.venv-seg50' and Path.cwd()==m.ROOT/'Models/segmentation50','environment')
    sys.path.insert(0,str(m.BENCH))
    import benchmark_v2 as bench
    import torch, cv2, numpy as np
    m.check(bench.SCORE==m.RULE['min_confidence'] and bench.SIDE==m.RULE['resolution'],'segmentation settings')
    for k in ('rf','yolo'):
        path=bench.W/bench.SPECS[k][1]
        m.check(path.resolve()==path and m.sha(path)==bench.SPECS[k][2],path)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    rows=[r for r in m.table(m.SPLIT/'manifest.csv') if r['split'] in ('train','val')]
    rot={r['source_sha256']:int(r['clockwise_degrees']) for r in m.table(m.PRE/'orientation.csv')}
    m.check([sum(r['split']==s for r in rows) for s in ['train','val']]==[2928,605] and
            len({r['sha256'] for r in rows})==3533 and len(rot)==135,'manifest')
    tune=json.loads((m.ROOT/'Results'/m.TUNE/'summary.json').read_bytes())
    folds=m.table(m.RF_CODE/'folds.csv')
    train={r['sha256'] for r in rows if r['split']=='train'}
    m.check(tune['best_epoch']==6 and tune['strict_reload'] and tune['checkpoint']['sha256']==m.TUNED_SHA
          and tune['original_manifest_sha']==m.sha(m.SPLIT/'manifest.csv') and version('rfdetr')=='1.14.1','checkpoint')
    m.check(len(folds)==len({r['sha256'] for r in folds})==250 and
            all(r['original_split']=='train' and r['sha256'] in train for r in folds),'segmentation leakage')
    bench.check_idle()
    start=bench.now()
    begin=time.monotonic()
    items=[]
    with bench.Watch() as watch, torch.no_grad():
        m.check(torch.cuda.device_count()==1 and 'Blackwell' in torch.cuda.get_device_name(0),'device')
        torch.cuda.set_per_process_memory_fraction(.2,0)
        random.seed(42)
        torch.manual_seed(42)
        np.random.seed(42)
        watch.check(poll=True)
        rf,rfparams=tuned_loader(bench)
        yo=None
        out.mkdir(mode=0o700)
        masks=out/'masks'
        masks.mkdir(mode=0o700)
        checked=set()
        def predict(img,k,fn,params):
            watch.check()
            result=fn(img)
            bench.check_result(result,img,k)
            if k not in checked:
                ps=list(params())
                m.check(ps and all(p.is_cuda and p.dtype==torch.float32 for p in ps if p.is_floating_point()),k)
                checked.add(k)
            return m.choose(result,bench.SPECS[k][4])
        print(bench.now(),runid,'Starting',len(rows),'images',flush=True)
        with (out/'masks.csv').open('x',newline='',encoding='utf8') as fh:
            for i,row in enumerate(rows,1):
                watch.check()
                img=m.open_photo(m.SPLIT,row,rot)
                best,rc=predict(img,'rf',rf,rfparams)
                yc=0
                if best is None:
                    if yo is None:
                        yo,yoparams=bench.loader('yolo')
                    best,yc=predict(img,'yolo',yo,yoparams)
                item={k:row[k] for k in ('split','relative_path','sha256','breed','split_group')}
                item.update(width=img.width,height=img.height,clockwise=rot.get(row['sha256'],0),
                            rf_count=rc,yolo_count=yc,yolo_tried=int(not rc),method='miss',score='',index='',
                            pixels=0,coverage=0.0,file='',mask_sha256='')
                if best is not None:
                    mask,area,score,index=best
                    path=masks/(row['sha256']+'.png')
                    with path.open('xb') as dst:
                        mask.save(dst,format='PNG',compress_level=2)
                    item.update(method='rf' if rc else 'yolo',score=score,index=index,pixels=area,
                                coverage=area/(img.width*img.height),file=path.name,mask_sha256=m.sha(path))
                if i==1:
                    writer=csv.DictWriter(fh,fieldnames=list(item))
                    writer.writeheader()
                items.append(item)
                writer.writerow(item)
                if i%100==0 or i in (1,2928,len(rows)):
                    fh.flush()
                    print(bench.now(),i,m.stats(items),'seconds',round(time.monotonic()-begin,1),flush=True)
        watch.check(poll=True)
        torch.cuda.synchronize()
        report=dict(run=runid,rule=m.RULE,counts=m.stats(items),images=len(items),test_images_used=0,
                    masks_sha256=m.sha(out/'masks.csv'),source_manifest_sha256=m.sha(m.SPLIT/'manifest.csv'),
                    machine=watch.start,monitor_samples=watch.samples,started_utc=start,finished_utc=bench.now(),
                    weights=dict(rf=m.TUNED_SHA,yolo=bench.SPECS['yolo'][2]),
                    fine_tune=m.TUNE,segmentation_epoch=6,segmentation_training_pool=250,validation_overlap=0,
                    prediction_api='RFDETRSeg2XLarge.predict PIL, class 0 mapped to cow ID 21 for common selection',
                    source={p:m.sha(m.HERE/p) for p in ('segment.py','mask_io.py','launch.py')},
                    torch=str(torch.__version__),versions={pkg:version(pkg) for pkg in ['ultralytics','rfdetr']},
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20,2),seconds=round(time.monotonic()-begin,2))
        bench.write(out/'segmentation.json',report)
        print(bench.now(),'COMPLETE',report['counts'],flush=True)

if __name__=='__main__':
    os.umask(0o077)
    os.nice(10)
    with (m.ROOT/'.tmp/experiment21-benchmark.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1])
