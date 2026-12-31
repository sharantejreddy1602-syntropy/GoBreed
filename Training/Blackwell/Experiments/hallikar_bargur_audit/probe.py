"""Inference-only probes of Hallikar vs Bargur. No updates, training, or test imagery."""
from pathlib import Path
import sys, io, os, json, csv, time, hashlib, math
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                  CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
os.umask(0o077)
here=Path(__file__).resolve().parent
root=here.parents[1]
assert root==Path('/home/user/codex-gpu/projects/GoBreed')==Path.cwd() and Path(sys.prefix)==root/'.venv'
ab=root/'Experiments/approach_b_tuned'
sys.path[:0]=[str(ab),str(root/'Experiments/dinov2_reg_large_4164')]
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import maximum_filter,minimum_filter
import torch
from safetensors.torch import load_file
from gobreed_model import source,build_model,CLASSES
from shared_gpu import Watch,check_idle
import mask_io as m

runs={'whole':m.REF,'old':m.ORIGINAL_B,'tuned':'approach-b-tuned-s42-20261229T204039Z'}
expected={'whole':'16050978dae187f5a69665381f032a1956492eb1cbaa50602d603ab7fe74d3b4',
          'old':'74bc5d4b84e2a4931824e125122fdd84a91872b7dac0b2b110270112a598ce49',
          'tuned':'40f0dbdfda2abf5f2ac9467950d341684c62603c26d7ac300fed5f2bf77744e1'}
dirs={k:root/'Results'/v for k,v in runs.items()}
report=dirs['tuned']/'Hallikar-review'
def js(f):return json.loads(f.read_bytes())
def indexed(p):
    items=m.table(p)
    result={r['relative_path']:r for r in items}
    assert len(result)==len(items)
    return result
def csvdata(data):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(data[0]))
    w.writeheader()
    w.writerows(data)
    return buf.getvalue().encode()
def process(row):
    p=row['relative_path']
    assert row['split'] in ('train','val') and row['breed'] in ('Hallikar','Bargur')
    rgb=m.open_photo(m.SPLIT,row,source.ROTATIONS)
    inputs={'whole':source.preprocess(rgb)}
    info={k:row[k] for k in ('relative_path','sha256','split','breed','animal_id','split_group')}
    info.update(luma='',p10='',p90='',coverage='',candidates='',mask_iou='',detector='',touch_edges='')
    masks={}
    for key in (('tuned',) if row['split']=='train' else ('old','tuned')):
        rec=records[key][p]
        assert all(rec[k]==row[k] for k in ['relative_path','breed','sha256','split','split_group'])
        if rec['method']=='miss':
            continue
        path=dirs[key]/'masks'/rec['file']
        assert path.resolve()==path and rec['file']==row['sha256']+'.png'
        blob=path.read_bytes()
        assert hashlib.sha256(blob).hexdigest()==rec['mask_sha256']
        with Image.open(io.BytesIO(blob)) as im:
            mask=im.copy()
        assert mask.size==rgb.size and mask.mode=='L'
        hist=mask.histogram()
        assert hist[255]==int(rec['pixels'])>0 and sum(hist[1:255])==0
        masks[key]=mask
        inputs[key]=source.preprocess(m.composite(rgb,mask))
    if 'tuned' in masks:
        mask=masks['tuned']
        arr=np.asarray(mask)
        keep=arr>0
        Y=np.asarray(rgb.convert('L'))[keep]
        rec=records['tuned'][p]
        info.update(luma=float(np.median(Y)),p10=float(np.percentile(Y,10)),p90=float(np.percentile(Y,90)),
                    coverage=float(keep.mean()),candidates=int(rec['rf_count'])+int(rec['yolo_count']),detector=rec['method'],
                    touch_edges=sum(bool(x.any()) for x in [keep[0,:],keep[-1,:],keep[:,0],keep[:,-1]]))
        if 'old' in masks:
            before=np.asarray(masks['old'])>0
            info['mask_iou']=float((before&keep).sum()/(before|keep).sum())
        if row['split']=='val':
            neutral=Image.new('RGB',rgb.size,tuple(m.RULE['background_rgb']))
            def take(k,im):
                inputs[k]=source.preprocess(im)
            for q in [25,50,75]:
                take('context'+str(q),Image.composite(rgb,Image.blend(neutral,rgb,q/100),mask))
            # A boundary stress test. Radius is one percent of the shorter photo dimension.
            size=2*max(1,round(.01*min(rgb.size)))+1
            for k,op in [('wider',maximum_filter),('narrower',minimum_filter)]:
                take(k,Image.composite(rgb,neutral,Image.fromarray(op(arr,size=size,mode='nearest'))))
            take('grey_animal',Image.composite(rgb.convert('L').convert('RGB'),neutral,mask))
            take('brighter_animal',Image.composite(rgb.point([min(255,j+40) for j in range(256)]*3),neutral,mask))
            take('grey_backdrop',Image.composite(rgb,Image.new('RGB',rgb.size,(117,117,117)),mask))
            take('hidden_animal',Image.composite(neutral,rgb,mask))
            take('silhouette',Image.composite(Image.new('RGB',rgb.size,(55,55,55)),neutral,mask))
    return info,inputs

def run():
    global records
    assert report.resolve()==report and not (report/'checks.json').exists()
    assert m.sha(m.SPLIT/'manifest.csv')=='42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4'
    assert m.sha(ab/'mask_io.py')=='296e32269e7d96676999359eb9c62b1065375929eabcef23f9b11a370cd0428a'
    records={k:indexed(dirs[k]/'masks.csv') for k in ('old','tuned')}
    for k in records:
        assert m.sha(dirs[k]/'masks.csv')==js(dirs[k]/'segmentation.json')['masks_sha256']
    refs={k:indexed(f/'validation_predictions.csv') for k,f in dirs.items()}
    rows=[r for r in m.table(m.SPLIT/'manifest.csv') if r['split'] in ('train','val') and r['breed'] in ('Hallikar','Bargur')]
    assert Counter((r['split'],r['breed']) for r in rows)=={('train','Hallikar'):410,('train','Bargur'):332,
                                                            ('val','Hallikar'):82,('val','Bargur'):71}
    paths={r['relative_path']:r for r in rows}
    assert len(paths)==len({r['sha256'] for r in rows})==895
    for k in ('split_group','animal_id','keep_together'):
        x,y=({r[k] for r in rows if r['split']==s and r[k]} for s in ['train','val'])
        assert x.isdisjoint(y)
    check_idle()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    net=build_model(encoder_dtype=torch.bfloat16,seed=42)
    heads={}
    for k,run in runs.items():
        head=root/'Checkpoints'/run/'best_head.safetensors'
        assert m.sha(head)==expected[k]
        assert js(dirs[k]/'verified.json')['best_replayed']
        heads[k]=torch.nn.Linear(1024,5)
        heads[k].load_state_dict(load_file(head,device='cpu'),strict=True)
        heads[k].eval().requires_grad_(False)
    tic=time.monotonic()
    feat={}
    info=[]
    with Watch() as guard, torch.inference_mode():
        torch.cuda.set_per_process_memory_fraction(.16,0)
        net=net.cuda().eval()
        batch=[]
        def send():
            if not batch:return
            guard.check()
            code=net.features(torch.stack([x[2] for x in batch]).cuda()).cpu()
            assert torch.isfinite(code).all()
            for i,(p,k,_) in enumerate(batch):
                feat[p,k]=code[i].clone()
            batch.clear()
        with ThreadPoolExecutor(max_workers=3) as pool:
            for start in range(0,len(rows),32):
                for stat,inputs in pool.map(process,rows[start:start+32]):
                    info.append(stat)
                    for name,x in inputs.items():
                        batch.append((stat['relative_path'],name,x))
                        if len(batch)==32:send()
                guard.check()
                if start%224==0:print(len(info),'photos processed',len(feat),'embeddings',flush=True)
        send()
        guard.check(poll=True)
        peak=torch.cuda.max_memory_allocated()/2**20
        gpu=guard.start
        assert not any(p.grad is not None for p in net.parameters())
        del net
        torch.cuda.empty_cache()
    probe=[]
    check={}
    with torch.inference_mode():
        idx=[(p,t) for p,t in feat if paths[p]['split']=='val']
        codes=torch.stack([feat[k] for k in idx])
        for name,head in heads.items():
            logits=head(codes)
            probs=logits.softmax(1).tolist()
            output={}
            for (p,t),dist,z in zip(idx,probs,logits.tolist(),strict=True):
                pred=CLASSES[dist.index(max(dist))]
                probe.append(dict(relative_path=p,head=name,input=t,prediction=pred,margin_H_minus_B=z[2]-z[0],
                                   **{'prob_'+k:v for k,v in zip(CLASSES,dist,strict=True)}))
                if t==name:output[p]=(pred,dist)
            error=[]
            diff=[]
            n=0
            for p,r in paths.items():
                if r['split']!='val':continue
                ref=refs[name][p]
                assert ref['breed']==r['breed'] and ref['split_group']==r['split_group']
                if p not in output:
                    assert ref['prediction']=='abstain'
                    continue
                pred,dist=output[p]
                if pred!=ref['prediction']:error.append([p,pred,ref['prediction']])
                n+=1
                diff.extend(abs(d-float(ref['prob_'+k])) for d,k in zip(dist,CLASSES,strict=True))
            check[name]=dict(n=n,changed=error,max_probability_change=max(diff))
        print('Replay',check,flush=True)
        # Cosine nearest training examples within two breeds. One maximum per split group for the group list.
        near=[]
        for name in ['whole','tuned']:
            train=[p for p,r in paths.items() if r['split']=='train' and (p,name) in feat]
            val=[p for p,r in paths.items() if r['split']=='val' and (p,name) in feat]
            def matrix(ps):return torch.nn.functional.normalize(torch.stack([feat[p,name] for p in ps]),dim=1)
            cos=matrix(val)@matrix(train).T
            for p,dists in zip(val,cos,strict=True):
                counts=Counter()
                seen=set()
                for i in torch.argsort(dists,descending=True).tolist():
                    t=paths[train[i]]
                    group=t['split_group']
                    if group in seen:continue
                    seen.add(group)
                    breed=t['breed']
                    counts[breed]+=1
                    if counts[breed]<=5:
                        near.append(dict(relative_path=p,input=name,breed=breed,group_rank=len(seen),within_breed=counts[breed],
                                         group=group,example=train[i],similarity=float(dists[i])))
                    if min(counts['Hallikar'],counts['Bargur'])>=5:break
    status=dict(replay=check,heads=expected,photos=len(rows),training=742,validation=153,test_images_used=0,weights_updated=False,
                validation_group_overlap=0,embeddings=len(feat),peak_mib=peak,gpu=gpu,gpu_checks=guard.samples,
                probe_sha256=m.sha(Path(__file__).resolve()),seconds=time.monotonic()-tic)
    report.mkdir(mode=0o700,exist_ok=True)
    for k,v in [('inputs.csv',info),('probes.csv',probe),('neighbors.csv',near),('checks.json',status)]:
        f=report/k
        assert f.resolve()==f
        blob=csvdata(v) if type(v)==list else (json.dumps(v,indent=2)+'\n').encode()
        with f.open('xb') as s:s.write(blob)
        print(k,len(blob),m.sha(f),flush=True)
    print('Inference complete',len(feat),'features',round(status['seconds'],1),'s',flush=True)
if __name__=='__main__':
    run()
