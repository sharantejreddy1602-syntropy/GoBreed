"""Fixed Experiment 23.c replay and counterfactual views. Inference only on Blackwell."""
import os,sys,time,hashlib,fcntl,subprocess,io,json,functools,threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path as P
from datetime import datetime,timezone
root=P.cwd()
assert root==P('/home/user/codex-gpu/projects/GoBreed') and P(sys.prefix)==root/'.venv'
assert subprocess.check_output(['hostname']).strip()==b'user-gpu' and __debug__
os.umask(0o077)
os.nice(10)
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
study=P(__file__).resolve().parent
assert study==root/'Experiments/background23c'
sys.path[:0]=[str(study)]+[str(root/'Experiments'/s) for s in ['approach_b_tuned','dinov2_reg_large_4164','experiment25']]
import torch,numpy as np
from safetensors.torch import load_file
from PIL import Image,ImageOps,ImageChops
from gobreed_model import source,build_model,CLASSES
from shared_gpu import Watch,check_idle
import mask_io as m
import crop25 as cg
from erase import block
def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def js(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,content):
    assert p.resolve()==p and p.parent==folder and not p.exists()
    with p.open('xb') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    return m.sha(p)
ref='experiment23c-s42-20261228T133317Z'
seg=root/'Results/approach-b-tuned-s42-20261229T204039Z'
folder=root/'Results/background23c-20261230T114324Z'
old=root/'Results'/ref
W=root/'Checkpoints'/ref/'best_head.safetensors'
exc=folder/'exclusion'
pre={W:'6b4c13d432ff421ef414a83d44755d6b628f151a20209d9e00cbb662ed85164d',
 old/'verified.json':'0862ed7aa56fdbf3c7b70e9a8a40de521eeb58c9ae662d77f155aa10a529d634',
 old/'validation_predictions.csv':'ff3f7b7b81ac259311253866f4a86f6672cd4e936606fe261bcaacf0e00eb0f7',
 old/'settings.json':'f36c7e161036e462dc00d3b841c585ef699980c8b184fd9978ce5d29a7aa6307',
 m.SPLIT/'manifest.csv':'42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4',
 seg/'masks.csv':'cd3e803237a6b0126e8b4cc58ef241f17d22fb22a70bc74177fde000c5843884',
 folder/'plan.json':'6bb5b5ce5314f625fc1b9c645711382a9c961fe7d59388d3cb86b3a67c575771',
 exc/'checked.json':'a6d8d61df2b295fab8840d9d96dab7ee5ee78623d31c06cff3acfeb15038ee41',
 P(cg.__file__):'7815883ace3a0aca92f388bfc22af7a2e958c9871ff1fbc7608ce43252be0f44',
 P(m.__file__):'296e32269e7d96676999359eb9c62b1065375929eabcef23f9b11a370cd0428a'}
for p,h in pre.items():assert m.sha(p)==h,p
plan=js(folder/'plan.json')
U=js(exc/'checked.json')['records']
M={r['sha256']:r for r in m.table(seg/'masks.csv')}
src=source.read_manifest(m.SPLIT)
V=[r for r in src if r['split']=='val']
T={r['sha256']:r for r in src if r['split']=='train'}
matched=[i for i,r in enumerate(V) if r['sha256'] in plan['patches']]
assert len(V)==605 and len(matched)==599 and len(T)==2928
assert [i for i,r in enumerate(V) if M[r['sha256']]['method']!='miss']==matched
assert not {r['split_group'] for r in V}&{r['split_group'] for r in T.values()}
prev=m.table(old/'validation_predictions.csv')
assert [r['relative_path'] for r in V]==[r['relative_path'] for r in prev]
def load(r):
    assert r['split'] in ['train','val']
    key=r['sha256']
    rec=M[key]
    assert all(rec[k]==r[k] for k in ('split','breed','split_group','relative_path','sha256'))
    rgb=m.open_photo(m.SPLIT,r,source.ROTATIONS)
    if rec['method']=='miss':return rgb,None
    mask=cg.read_mask(seg/'masks',rec)
    assert mask.size==rgb.size and mask.histogram()[255]==int(rec['pixels']) and sum(mask.histogram()[1:255])==0
    return rgb,mask
def donors():
    patch,scene,external={},{},{}
    for rec in plan['donors']:
        r=T[rec['key']]
        assert r['breed']==rec['breed'] and r['split_group']==rec['group']
        im,mask=load(r)
        assert not mask.crop(rec['box']).getbbox()
        patch['patch_'+rec['id']]=im.crop(rec['box'])
        scene['wide_'+rec['id']]=block(im,mask)
    for rec in plan['external']:
        p=folder/'external'/(rec['id']+'.png')
        assert m.sha(p)==rec['prepared_sha256']
        with Image.open(p) as img:
            assert img.size==(960,720) and img.mode=='RGB'
            external['external_'+rec['id']]=img.copy()
    assert len(patch)==len(scene)==20 and len(external)==4
    return {**patch,**external,**scene}
def validate(i):
    r=V[i]
    assert r['split']=='val'
    key=r['sha256']
    im,mask=load(r)
    x={'original':source.preprocess(im)}
    if mask is not None:
        row=plan['patches'][key]
        assert row['i']==i and row['key']==key
        p=exc/(key+'.png')
        assert m.sha(p)==U[key]['union_sha']
        with Image.open(p) as a:union=a.copy()
        assert not ImageChops.subtract(mask,union).getbbox()
        assert not union.crop(row['box']).getbbox()
        x['neutral']=source.preprocess(m.composite(im,mask))
        x['patch']=source.preprocess(im.crop(row['box']))
        x['erased']=source.preprocess(block(im,union,row['more']))
    return im,mask,x
def run():
    started=now()
    assert not (folder/'finished.json').exists() and not (folder/'responses.npz').exists()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    idle=check_idle()
    v=js(old/'verified.json')
    cfg=js(old/'settings.json')
    assert v['status']=='PASS' and v['best_replayed'] and v['best_epoch']==16 and v['test_images_used']==0
    assert v['checkpoints'][W.name]==m.sha(W) and list(CLASSES)==cfg['data']['classes']
    print(now(),'Verified 23.c checkpoint and manifests',flush=True)
    bank=donors()
    @functools.lru_cache(maxsize=144)
    def background(name,size):return ImageOps.fit(bank[name],size,method=Image.Resampling.BICUBIC)
    def composite(item,name):
        im,mask,_=item
        if mask is None:return empty
        candidate=Image.composite(im,background(name,im.size),mask)
        return source.preprocess(candidate)
    net=build_model(encoder_dtype=torch.bfloat16,seed=42)
    net.head.load_state_dict(load_file(W,device='cpu'),strict=True)
    net.eval().requires_grad_(False)
    assert all(not p.requires_grad for p in net.parameters())
    empty=torch.zeros((3,224,224))
    names=['original','neutral','patch','erased',*bank]
    assert len(names)==48
    probs=np.full((len(V),len(names),5),np.nan,dtype=np.float32)
    frames={}
    errors=[]
    print(now(),'Ready',len(names),'views',flush=True)
    with Watch() as guard,torch.inference_mode(),ThreadPoolExecutor(max_workers=4) as pool:
        torch.cuda.set_per_process_memory_fraction(.20,0)
        net=net.cuda().eval()
        def score(pixels):
            guard.check()
            pred=net(torch.stack(pixels).cuda()).cpu()
            assert pred.isfinite().all()
            return pred.softmax(1).numpy()
        # Reference replay before any changed views are scored.
        for s in range(0,len(V),32):
            ids=list(range(s,min(s+32,len(V))))
            def original(i):return source.preprocess(m.open_photo(m.SPLIT,V[i],source.ROTATIONS))
            batch=list(pool.map(original,ids))
            pp=score(batch)
            probs[ids,0]=pp
            for i,pixels,q in zip(ids,batch,pp):
                row=prev[i]
                assert row['breed']==V[i]['breed'] and CLASSES[q.argmax()]==row['prediction']
                errors.append(max(abs(float(q[j])-float(row['prob_'+b])) for j,b in enumerate(CLASSES)))
                frames[i]=sha(pixels.numpy().tobytes())
        assert len(errors)==605 and max(errors)<1e-6
        print(now(),'All 605 original scores replayed. Max difference',max(errors),flush=True)
        for s in range(0,len(V),32):
            ids=list(range(s,min(s+32,len(V))))
            batch=list(pool.map(validate,ids))
            valid=[j for j,item in enumerate(batch) if item[1] is not None]
            indices=[ids[j] for j in valid]
            for i,item in zip(ids,batch):assert sha(item[2]['original'].numpy().tobytes())==frames[i]
            for j,name in enumerate(names[1:],1):
                if name in bank:
                    pixels=list(pool.map(lambda sample:composite(sample,name),batch))
                else:pixels=[item[2].get(name,empty) for item in batch]
                pp=score(pixels)
                probs[indices,j]=pp[valid]
            guard.check(poll=True)
            print(now(),'Scored through',ids[-1]+1,'of 605',flush=True)
        peak=torch.cuda.max_memory_allocated()/2**20
        guard.check(poll=True)
    assert np.isfinite(probs[matched]).all() and np.isnan(probs[list(set(range(605))-set(matched)),1:]).all()
    assert np.isfinite(probs[:,0]).all() and np.abs(probs[matched].sum(axis=-1)-1).max()<1e-5
    data=io.BytesIO()
    np.savez_compressed(data,p=probs,view=np.array(names),keys=np.array([r['sha256'] for r in V]),matched=np.asarray(matched))
    h=write(folder/'responses.npz',data.getvalue())
    assert m.sha(W)==pre[W]
    result=dict(status='PASS',started_utc=started,completed_utc=now(),reference=ref,best_epoch=16,
        classifier_sha256=m.sha(W),probabilities_sha256=h,classes=CLASSES,views=names,valid_masks=len(matched),original_count=605,
        original_max_abs_error=max(errors),scored_images=605+47*len(matched),test_images_used=0,optimizer_steps=0,
        validation_groups=len({r['split_group'] for r in V}),gpu=idle,watch_samples=guard.samples,peak_MiB=peak,
        inputs={str(k.relative_to(root)):v for k,v in pre.items()},code={f.name:m.sha(f) for f in [P(__file__),study/'erase.py']})
    write(folder/'finished.json',json.dumps(result,indent=2).encode())
    print(now(),'VERIFIED',result['scored_images'],flush=True)
if __name__=='__main__':
    with (root/'.tmp/experiment21-benchmark.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
