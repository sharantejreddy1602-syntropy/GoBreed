"""GoBreed Gir / Ongole review. Inference only. Run on the private Blackwell project from stdin or a file."""
from pathlib import Path as P
import sys,os,io,hashlib,json,math,subprocess,fcntl,time
from collections import Counter
os.environ.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
 NUMEXPR_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1')
os.nice(10)
root=P.cwd()
assert root==P('/home/user/codex-gpu/projects/GoBreed') and P(sys.prefix)==root/'.venv'
assert subprocess.check_output(['hostname']).strip()==b'user-gpu' and __debug__
ex=root/'Experiments'
sys.path[:0]=[str(ex/sub) for sub in ('experiment25','dinov2_reg_large_4164','approach_b_tuned')]
import torch,numpy as np
from PIL import Image
from gobreed_model import build_model,source,CLASSES
from safetensors.torch import load_file
import mask_io as m
import crop25 as cg
from shared_gpu import Watch,check_idle
def js(p):return json.loads(p.read_bytes())
A='experiment24a-s42-20261230T072518Z'
B='experiment25-s42-20261230T101840Z'
R=root/'Results'
seg=R/'approach-b-tuned-s42-20261229T204039Z'
def indexed(p):
    data=m.table(p)
    q={r['relative_path']:r for r in data}
    assert len(q)==len(data)
    return q
def views(row,record,g):
    assert row['split']=='val' and all(row[s]==record[s]==g[s] for s in ['sha256','relative_path','breed','split','split_group'])
    im=m.open_photo(m.SPLIT,row,source.ROTATIONS)
    mask=cg.read_mask(seg/'masks',record)
    bounds,cropped=cg.verify(im,mask,record)
    assert all(g[k]==str(x) for k,x in bounds.items())
    frame=m.composite(im,mask)
    z={'full':source.preprocess(frame),'crop':source.preprocess(cropped)}
    if row['breed']!='Gir':return z
    # Reposition the native masked bounding box in the same original-size frame.
    x,y,X,Y=mask.getbbox()
    move=((im.width-X+x)//2,(im.height-Y+y)//2)
    centered=Image.new('RGB',im.size,cg.BG)
    centered.paste(frame.crop((x,y,X,Y)),move)
    assert centered.crop((move[0],move[1],move[0]+X-x,move[1]+Y-y)).tobytes()==frame.crop((x,y,X,Y)).tobytes()
    z['center']=source.preprocess(centered)
    # Second centering check. Integer translation of pixels already resampled by the production fit.
    # Move every non-background pixel including the bicubic halo, preserving the existing padding.
    w,h=[max(1,(224*t+max(im.size)//2)//max(im.size)) for t in im.size]
    u,v=(224-w)//2,(224-h)//2
    plain=source.preprocess(Image.new('RGB',im.size,cg.BG))
    src=z['full']
    nz=torch.nonzero((plain!=src).any(dim=0))
    top,left=nz.amin(0).tolist()
    bot,right=(nz.amax(0)+1).tolist()
    destx=u+(w-right+left)//2
    desty=v+(h-bot+top)//2
    t=plain.clone()
    t[:,desty:desty+bot-top,destx:destx+right-left]=src[:,top:bot,left:right]
    assert int((t!=plain).sum())==int((src!=plain).sum())
    z['shift']=t
    return z
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    idle=check_idle()
    checks={R/A/'verified.json':'9ef78dc150209f86993898649d6fa564646d76c0b842b047b19b34b44b5ac6ab',
            R/B/'verified.json':'766138e52c8c99b3de601c497b73fc9f2aacb871e47d55c3a84dc01cb41157f5',
            m.SPLIT/'manifest.csv':'42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4',
            seg/'masks.csv':'cd3e803237a6b0126e8b4cc58ef241f17d22fb22a70bc74177fde000c5843884',
            R/B/'crop_index.csv':'cd2ac8d04c71a3668edf1483e3918f749d93c9d226818e91bdcca869999e9953',
            P(cg.__file__):'7815883ace3a0aca92f388bfc22af7a2e958c9871ff1fbc7608ce43252be0f44',
            P(m.__file__):'296e32269e7d96676999359eb9c62b1065375929eabcef23f9b11a370cd0428a'}
    for p,h in checks.items():assert m.sha(p)==h,p
    paths={'24a':A,'25':B}
    heads={}
    for key,run in paths.items():
        ref=js(R/run/'verified.json')
        path=root/'Checkpoints'/run/'best_head.safetensors'
        assert ref['best_replayed'] and ref['test_images_used']==0 and ref['status']=='PASS'
        assert m.sha(path)==ref['checkpoints'][path.name]
        checks[path]=m.sha(path)
        layer=torch.nn.Linear(1024,len(CLASSES))
        layer.load_state_dict(load_file(path,device='cpu'),strict=True)
        heads[key]=layer.eval().requires_grad_(False)
    net=build_model(encoder_dtype=torch.bfloat16,seed=42)
    net.eval().requires_grad_(False)
    raw=source.read_manifest(m.SPLIT)
    val=[r for r in raw if r['split']=='val']
    masks=indexed(seg/'masks.csv')
    geo=indexed(R/B/'crop_index.csv')
    expected={('24a','full'):indexed(R/A/'validation_predictions.csv'),('25','crop'):indexed(R/B/'validation_predictions.csv'),
              ('25','full'):indexed(R/B/'uncropped'/'validation_predictions.csv')}
    items={}
    assert len(val)==605
    with Watch() as guard,torch.inference_mode():
        torch.cuda.set_per_process_memory_fraction(.16,0)
        net=net.cuda()
        heads={k:v.cuda() for k,v in heads.items()}
        for start in range(0,len(val),32):
            # Match the original validation batch membership and size, including mask misses.
            rows=[r for r in val[start:start+32] if masks[r['relative_path']]['method']!='miss']
            frames=[views(r,masks[r['relative_path']],geo[r['relative_path']]) for r in rows]
            for row in rows:
                p=row['relative_path']
                assert p not in items and p.startswith('val/')
                items[p]={'sha256':row['sha256'],'breed':row['breed'],'outputs':{}}
            for name in ['full','crop','center','shift']:
                subset=[i for i,d in enumerate(frames) if name in d]
                if not subset:continue
                guard.check()
                batch=torch.zeros((len(rows),3,224,224))
                for i in subset:batch[i]=frames[i][name]
                f=net.features(batch.cuda())
                for tag,h in heads.items():
                    logits=h(f).cpu()
                    assert torch.isfinite(logits).all()
                    prob=logits.softmax(dim=1)
                    for i in subset:
                        p=rows[i]['relative_path']
                        items[p]['outputs'][tag+'_'+name]={'p':prob[i].tolist(),'gap':float(logits[i,1]-logits[i,3])}
            guard.check(poll=True)
        peak=torch.cuda.max_memory_allocated()/2**20
    verified={}
    for (k,v),pred in expected.items():
        errors=[]
        for p,u in items.items():
            row=pred[p]
            assert row['sha256']==u['sha256']
            q=u['outputs'][k+'_'+v]['p']
            assert CLASSES[q.index(max(q))]==row['prediction']
            errors.append(max(abs(x-float(row['prob_'+c])) for c,x in zip(CLASSES,q)))
        assert len(errors)==599 and max(errors)<1e-5,max(errors)
        verified[k+'_'+v]=dict(count=len(errors),max_probability_difference=max(errors))
    assert sum(i['breed']=='Gir' for i in items.values())==279
    print(json.dumps(dict(status='PASS',classes=CLASSES,heads=paths,identity_checks={str(k.relative_to(root)):v for k,v in checks.items()},
        validation_records=len(val),valid_masks=len(items),test_images_used=0,head_updates=0,reference_checks=verified,
        gpu=idle['name'],watch_samples=guard.samples,peak_MiB=peak,rows=items),allow_nan=False,separators=(',',':')))
if __name__=='__main__':
    with (root/'.tmp/experiment21-benchmark.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
