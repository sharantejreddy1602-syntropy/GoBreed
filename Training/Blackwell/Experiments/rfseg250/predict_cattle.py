"""Offline RF-DETR Seg 2XL inference for the GoBreed whole-animal checkpoint."""
import argparse,json,os,hashlib
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("RFDETR_NO_TELEMETRY","1")
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from rfdetr.models.lwdetr import build_model_from_config
from rfdetr.config import RFDETRSeg2XLargeConfig
SIDE=768
def load_model(path,device="cpu"):
    """Load only the local checkpoint. The builder constructs the architecture without a remote fetch."""
    path=Path(path)
    with safe_open(str(path),framework="pt",device="cpu") as f:
        info=f.metadata() or {}
    if info.get('architecture')!='RFDETRSeg2XLarge' or info.get('labels')!='0 cattle' or info.get('resolution')!='768':
        raise ValueError('Expected the GoBreed RF-DETR Seg 2XL cattle checkpoint')
    cfg=RFDETRSeg2XLargeConfig(device='cpu',num_classes=1,group_detr=13,pretrain_weights=str(path))
    model=build_model_from_config(cfg)
    model.load_state_dict(load_file(str(path),device='cpu'),strict=True)
    return model.to(device).eval()
def preprocess(bgr,device):
    if bgr is None or bgr.ndim!=3 or bgr.dtype!=np.uint8 or bgr.shape[2]!=3:
        raise ValueError('Expected an unsigned 8-bit OpenCV BGR image')
    rgb=cv2.cvtColor(cv2.resize(bgr,(SIDE,SIDE),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
    inp=torch.from_numpy(rgb).to(device).float().permute(2,0,1)/255.
    return ((inp-inp.new_tensor([.485,.456,.406])[:,None,None])/inp.new_tensor([.229,.224,.225])[:,None,None])[None].contiguous()
@torch.inference_mode()
def predict(model,bgr,threshold=.5):
    """Return individual binary masks at the source image dimensions. No fallback or manual editing."""
    if not 0<threshold<=1:raise ValueError('Score threshold must be in (0,1]')
    device=next(model.parameters()).device
    outputs=model(preprocess(bgr,device))
    values,order=outputs['pred_logits'][0,:,0].sigmoid().topk(100)
    count=int((values>=threshold).sum())
    result=[]
    for score,j in zip(values[:count].tolist(),order[:count].tolist()):
        logit=outputs['pred_masks'][0,j]
        mask=(F.interpolate(logit[None,None].float(),bgr.shape[:2],mode='bilinear',align_corners=False)[0,0]>0).cpu().numpy()
        if not mask.any():continue
        result.append(dict(score=float(score),bbox=list(cv2.boundingRect(mask.astype('uint8'))),mask=mask))
    return result
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("weights",type=Path)
    parser.add_argument("image",type=Path)
    parser.add_argument("out",type=Path,help="A new directory for mask PNG files and detections.json")
    parser.add_argument("--device",choices=['cpu','cuda'],default='cpu')
    parser.add_argument("--threshold",type=float,default=.50)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    raw=args.image.read_bytes()
    frame=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
    model=load_model(args.weights,args.device)
    preds=predict(model,frame,args.threshold)
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for i,record in enumerate(preds,1):
        f=f'cattle-{i:02d}.png'
        ok,png=cv2.imencode('.png',record['mask'].astype('uint8')*255)
        if not ok:raise ValueError('Cannot encode mask')
        (args.out/f).write_bytes(png.tobytes())
        rows.append(dict(instance=i,category='cattle',score=record['score'],bbox_xywh=record['bbox'],file=f))
    out=dict(source_sha256=hashlib.sha256(raw).hexdigest(),threshold=args.threshold,instances=rows)
    (args.out/'detections.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(len(rows),'cattle mask(s) written to',args.out)
if __name__=='__main__':main()
