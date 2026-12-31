"""Shared rules for the automatic-only whole-animal run."""
import csv, hashlib, io, json, os, re
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'Experiments/dinov2_reg_large_4164'
SPLIT = ROOT / 'Dataset/Working Split'
PRE = ROOT / 'Preprocessing/working'
BENCH = ROOT / 'Experiments/segmentation50'
REF = 'experiment21-s42-20261226T170024Z'
TUNE = 'rfseg250-s42-20261229'
TUNED = ROOT/'Checkpoints'/TUNE/'best.safetensors'
RF_CODE = ROOT/'Experiments/rfseg250'
TUNED_SHA = 'c34fd908ecf506051b4c1958b88a74c96e30457a640fdc1a60d4332338735897'
ORIGINAL_B = 'approach-b-s42-20261229T112257Z'
RULE = dict(primary='RF-DETR Seg 2XL, GoBreed epoch 6',primary_checkpoint=TUNE,primary_channel=0, fallback='YOLO26x-seg', min_confidence=0.50,
            resolution=768, precision='FP32', target='cow', selection='largest nonempty mask, then confidence',
            fallback_when='no nonempty cow mask', manual_corrections=False,
            background_rgb=[124,116,104], crop=False, coordinates='oriented original photograph',
            failed_train='omit from gradient, preserve batch order', failed_val='abstain and count as a miss',
            secondary_analysis='route abstentions to the saved Experiment 21 predictions')
INTEGRITY = {
 'Checkpoints/'+TUNE+'/best.safetensors':TUNED_SHA,
 'Experiments/rfseg250/predict_cattle.py':'3e33f16e93fcd0ccc2e8b7161e6607e92bf7e84bae284cfd4246edaf0f88f3d7',
 'Experiments/rfseg250/folds.csv':'0e9df7d5b417f1a590b596988310718007b7e1ca98c764aad4b61721f6c08c92',
 'Results/'+TUNE+'/summary.json':'7a9a77ead08f58e7804861287569920cbc99cc106d6121b1bea619cb3c48c796',
 'Results/'+ORIGINAL_B+'/masks.csv':'3db8d9c82667ef14509b147a0a02239b28a873f5fadf148601076deb6cb8f9b0',
 'Results/'+ORIGINAL_B+'/validation_predictions.csv':'9774327da2e0ed666643f9ab9b460741a4b671e6a4eef6d7cd43db6df7fc2509',
 'Experiments/segmentation50/benchmark_v2.py':'15642837e3bf479a6a6e9f018657c1b73cdbeaae44b5894bfd85df00c63cd9ca',
 'Experiments/experiment22/shared_gpu.py':'33a48b01b983e285df24da9a4603707df66b839f8e2b4772ace3d2157b0faf0e',
 'Preprocessing/working/input_pipeline.py':'4988845c898e0616b8ca2f1abc54e92155845e16dada21940bf0dba0204548b0',
 'Preprocessing/working/orientation.csv':'4b9003c89fc6ff0616b3be0170009c2aab0288f9cac53f31c5b57842a707dd40',
 'Dataset/Working Split/manifest.csv':'42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4'}
BASE_FILES = {
 "train_official.py": "d2a54c3028d6260ff6a3a1ecbf0c4c959d57d93d62d225ab2073bcf4c6170939",
 "gobreed_model.py": "e311aace370a2ffb604336a4761ca00b63e49fbeb81fa5a0aca77b8297cc5db0",
 "experiment21_settings.py": "3020dc5796b29af795eb26dcc46ed7ccf05580c8ca2fba7312eb623e41127a78",
 "shared_gpu.py": "33a48b01b983e285df24da9a4603707df66b839f8e2b4772ace3d2157b0faf0e",
 "checkpoint.py": "646704b429e5226565bb8a195b878fc06e9bfbc7c66f550014846c9ddd2a9a71",
 "screen_protocol.json": "e0d2894cb2be4b9875b3cd057c838428a6b6653c73f2509d4428af3931d7a59a",
 "experiment21.json": "0853957f6c5a34c0d97c7e3f7ccc03fc5159244ac483194d50374e2438141117"
}
INTEGRITY.update({'Experiments/dinov2_reg_large_4164/'+k:v for k,v in BASE_FILES.items()})

def check(ok, reason):
    if not ok:
        raise ValueError(str(reason))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def table(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def project(run):
    check(ROOT==Path('/home/user/codex-gpu/projects/GoBreed') and HERE.name=='approach_b_tuned','project root')
    check(re.fullmatch(r'approach-b-tuned-s42-\d{8}T\d{6}Z',run),'run ID')
    for name,h in INTEGRITY.items():
        check((ROOT/name).resolve()==ROOT/name and sha(ROOT/name)==h,name)
    out=ROOT/'Results'/run
    check(out.resolve()==out and (out/'masks').resolve()==out/'masks','output location')
    return out

def open_photo(directory,row,rotations):
    check(row['split'] in ('train','val'),'unsupported split')
    file=directory/row['relative_path']
    check(file.is_relative_to(directory/row['split']) and file.resolve()==file,file)
    blob=file.read_bytes()
    check(hashlib.sha256(blob).hexdigest()==row['sha256'],file)
    with Image.open(io.BytesIO(blob)) as im:
        rgb=ImageOps.exif_transpose(im).convert('RGB')
    check(rgb.size==(int(row['width']),int(row['height'])),file)
    turn=rotations.get(row['sha256'],0)
    check(turn in (0,90),'unrecognized orientation')
    if turn:
        rgb=rgb.transpose(Image.Transpose.ROTATE_270)
    rgb.info.clear()
    return rgb

def choose(result, cow_id):
    import numpy as np
    boxes,scores,ids,names,arr=result
    if arr is None:
        check(len(ids)==0,'detections with no mask array')
        return None,0
    candidates=[]
    for i,(label,score) in enumerate(zip(ids,scores)):
        if int(label)==cow_id and float(score)>=RULE['min_confidence']-1e-6:
            area=int(np.count_nonzero(arr[i]>0))
            if area:
                candidates.append((area,float(score),-i))
    if not candidates:
        return None,0
    area,score,neg=max(candidates)
    mask=Image.fromarray((arr[-neg]>0).astype('uint8')*255)
    return (mask,area,score,-neg),len(candidates)

def composite(rgb,mask):
    check(mask.size==rgb.size and mask.mode=='L','mask geometry')
    return Image.composite(rgb,Image.new('RGB',rgb.size,tuple(RULE['background_rgb'])),mask)

def masked(dir_in,row,rotations,dir_out,item,source):
    check(item['split']==row['split'] and item['sha256']==row['sha256'],'mask mapping')
    if item['method']=='miss':
        return None
    check(item['method'] in ('rf','yolo') and item['file']==row['sha256']+'.png','mask name')
    rgb=open_photo(dir_in,row,rotations)
    p=dir_out/'masks'/item['file']
    check(p.resolve()==p,p)
    raw=p.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==item['mask_sha256'],p)
    with Image.open(io.BytesIO(raw)) as m:
        hist=m.histogram()
        check(m.mode=='L' and hist[255]==int(item['pixels'])>0 and sum(hist[1:255])==0,p)
        cutout=composite(rgb,m)
    # Camera orientation was already applied above. Reuse the audited resize and normalization once.
    return source.preprocess(cutout)

def stats(items):
    return {s:dict(Counter(r['method'] for r in items if r['split']==s)) for s in ('train','val')}
