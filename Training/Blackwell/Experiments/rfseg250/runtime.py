"""Guards, data and model setup for reviewed GoBreed cattle instance masks."""
from pathlib import Path
import sys,os,hashlib,json,csv,zipfile,io,subprocess,fcntl,random,math,time
from datetime import datetime,timezone
E=Path(__file__).resolve().parent
R=E.parents[1]
assert R==Path('/home/user/codex-gpu/projects/GoBreed') and E.name=='rfseg250'
assert not sys.flags.optimize and sys.flags.isolated
os.umask(0o077)
TAG='rfseg250-s42-20261229'
O=R/'Results'/TAG
C=R/'Checkpoints'/TAG
W=R/'Models/segmentation50/rf-detr-seg-xxlarge.pt'
Z=R/'Results/maskreview250-20261229/GoBreed-Reviewed250.zip'
V=R/'.venv-seg50'
S=768
B=8
SEED=42
EPOCHS=25
PATIENCE=6
def secure(p):
    assert p.resolve()==p and p.is_relative_to(R) and '..' not in p.parts
    return p
def sha(p):return hashlib.sha256(secure(p).read_bytes()).hexdigest()
def put(p,data):
    secure(p)
    assert p.parent in [C,O]
    if isinstance(data,str):data=data.encode()
    with p.open('xb') as f:f.write(data)
def savej(p,obj):put(p,json.dumps(obj,allow_nan=False,indent=2)+'\n')
def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
base=R/'Experiments/dinov2_reg_large_4164'
assert sha(base/'shared_gpu.py')=='33a48b01b983e285df24da9a4603707df66b839f8e2b4772ace3d2157b0faf0e'
sys.path.insert(0,str(base))
from shared_gpu import Watch,check_idle
def init():
    import torch,cv2,numpy as np
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    assert torch.cuda.device_count()==1 and 'Blackwell' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(.52)
    torch.set_float32_matmul_precision('high')
    assert sha(W)=='f6e06ac5ebafd3f9f6f01c55a7f53b8785a1697037063a6adeb737c4c6ce4838'
    assert sha(Z)=='ba1f03fa316ae0c676d12a0ba29cedfbfb1335b828aeaade7e21aad3294f0fbe'
    assert sha(E/'folds.csv')=='0e9df7d5b417f1a590b596988310718007b7e1ca98c764aad4b61721f6c08c92'
def data(guard,fold=None,limit=None):
    import cv2,numpy as np,torch
    with zipfile.ZipFile(Z) as z:
        def get(k):return z.read('GoBreed-Reviewed250/'+k)
        def csvrows(k):return list(csv.DictReader(io.StringIO(get(k).decode())))
        photos=csvrows('photos.csv')
        masks=csvrows('masks.csv')
        folds=list(csv.DictReader(io.StringIO((E/'folds.csv').read_text())))
        assert len(photos)==len(folds)==250 and len(masks)==685
        for k in ['sha256','animal_id','split_group','keep_together','component']:
            assert not {r[k] for r in folds if r['fold']=='train' and r[k]}&{r[k] for r in folds if r['fold']=='validation' and r[k]}
        pool={'train':[],'validation':[]}
        for p,a in zip(photos,folds):
            guard.check()
            part=a['fold']
            i=int(a['image_id'])
            assert p['split']==a['original_split']=='train' and a['sha256']==p['sha256'] and p['image_id']==a['image_id']
            if fold and part!=fold:continue
            if limit and len(pool[part])>=limit:continue
            raw=get(p['file'])
            assert hashlib.sha256(raw).hexdigest()==a['sha256']
            im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            im=cv2.cvtColor(cv2.resize(im,(S,S),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
            gt=[];boxes=[];cautions=[]
            for m in masks:
                if m['image_id']!=a['image_id']:continue
                mask=cv2.imdecode(np.frombuffer(get(m['file']),np.uint8),0)
                fg=cv2.resize(mask,(S,S),interpolation=cv2.INTER_NEAREST_EXACT)
                x,y,w,h=cv2.boundingRect(fg)
                assert w>0 and h>0,(i,m['instance'])
                gt.append(fg>0)
                boxes.append([(x+w/2)/S,(y+h/2)/S,w/S,h/S])
                cautions.append(bool(m['caution']))
            assert len(gt)==int(a['instances'])
            pool[part].append(dict(i=i,breed=p['source_breed'],cautions=cautions,
                       img=torch.from_numpy(im).cuda(),masks=torch.from_numpy(np.stack(gt)).cuda(),
                       boxes=torch.tensor(boxes,device='cuda',dtype=torch.float32)))
    return pool
def batch(entries,train=False):
    import torch
    im=torch.stack([e['img'] for e in entries]).permute(0,3,1,2).float()/255.
    targets=[]
    if train:
        for j,e in enumerate(entries):
            gt=e['masks'];bb=e['boxes'].clone()
            if random.random()<.50:
                im[j]=im[j].flip(-1);gt=gt.flip(-1);bb[:,0]=1-bb[:,0]
            if random.random()<.60:
                # The same geometry is used by image, box and mask.
                a=random.uniform(.88,1.12);b=random.uniform(.90,1.10);s=random.uniform(.90,1.10)
                x=(im[j]-.45)*b+.45
                y=x.mean(0,keepdim=True)
                im[j]=((s*x+(1-s)*y)*a).clamp_(0,1)
            targets.append(dict(labels=torch.zeros(len(bb),dtype=torch.long,device='cuda'),boxes=bb,masks=gt))
    mean=im.new_tensor([.485,.456,.406])[None,:,None,None]
    std=im.new_tensor([.229,.224,.225])[None,:,None,None]
    return ((im-mean)/std).contiguous(),targets
def make():
    from rfdetr import RFDETRSeg2XLarge
    from importlib.metadata import version
    assert version('rfdetr')=='1.14.1'
    wrapper=RFDETRSeg2XLarge(device='cuda',pretrain_weights=str(W))
    assert wrapper.model_config.resolution==S and wrapper.model_config.group_detr==13
    net=wrapper.model.model
    assert net.class_embed.out_features==91
    return net.cuda().eval(),wrapper.model_config
def adapt(net,config):
    import torch,numpy as np
    from scipy.optimize import linear_sum_assignment
    from rfdetr.config import SegmentationTrainConfig
    from rfdetr.models.lwdetr import build_criterion_from_config
    from rfdetr.models import _assignment
    # Process-local assignment solver: same Hungarian objective, using the
    # existing SciPy installation in the absence of torch-hungarian.
    def solve(t):
        a=t.detach().float().cpu().numpy()
        pairs=np.stack([linear_sum_assignment(x) for x in a])
        return torch.from_numpy(pairs[:,0,:]).long(),torch.from_numpy(pairs[:,1,:]).long()
    _assignment._solve_to_indices=solve
    _assignment._solver_compiles_kernels=lambda cost:False
    original=net.class_embed.weight[21].detach().clone()
    net.reorder_detection_head([21,0])
    net.cuda()
    assert torch.equal(net.class_embed.weight[0],original)
    mc=config.model_copy(update={'num_classes':1})
    tc=SegmentationTrainConfig(dataset_dir=None,output_dir=str(O),batch_size=B,epochs=EPOCHS)
    criterion,_=build_criterion_from_config(mc,tc)
    criterion.cuda().train()
    net.backbone[0].encoder.requires_grad_(False)
    param={}
    for name,p in net.named_parameters():
        if not p.requires_grad:continue
        if 'class_embed' in name or 'segmentation_head' in name:lr=3e-5
        elif 'projector' in name:lr=5e-6
        else:lr=1e-5
        wd=0 if p.ndim==1 or name.endswith('.bias') else 1e-4
        param.setdefault((lr,wd),[]).append(p)
    optimizer=torch.optim.AdamW([dict(params=ps,lr=lr,base=lr,weight_decay=wd)
                         for (lr,wd),ps in param.items()],fused=True)
    return criterion,optimizer
def step(net,criterion,optimizer,entries,factor):
    import torch
    net.train()
    net.backbone[0].encoder.eval()
    for g in optimizer.param_groups:g['lr']=g['base']*factor
    optimizer.zero_grad(set_to_none=True)
    x,targets=batch(entries,True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        outputs=net(x)
    def fp32(y):
        if isinstance(y,torch.Tensor):return y.float() if y.dtype==torch.bfloat16 else y
        if isinstance(y,list):return [fp32(v) for v in y]
        if isinstance(y,dict):return {k:fp32(v) for k,v in y.items()}
        return y
    losses=criterion(fp32(outputs),targets)
    assert 'loss_mask_dice' in losses and 'loss_mask_ce' in losses and 'loss_bbox' in losses
    loss=sum(losses[k]*w for k,w in criterion.weight_dict.items() if k in losses)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True)
    assert net.class_embed.weight.grad is not None and any(p.grad is not None for p in net.segmentation_head.parameters())
    optimizer.step()
    return [float(t.detach()) for t in (loss,losses['loss_mask_ce'],losses['loss_mask_dice'],norm)]
