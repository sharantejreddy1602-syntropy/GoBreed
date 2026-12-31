"""Fixed classifier training inputs for Experiment 24. No changes to source data."""
from pathlib import Path
import sys, io, hashlib, json, os, re
from collections import Counter
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
AB=ROOT/'Experiments/approach_b_tuned'
E22=ROOT/'Experiments/experiment22'
sys.path.insert(0,str(AB))
import mask_io as m
sys.path.insert(0,str(m.BASE))
import torch
from torch.utils.data import DataLoader
from PIL import Image
import experiment21_settings as settings
from gobreed_model import source
from train_official import check,sha,safe,audit_data,HEAD_HASH
sys.path.insert(0,str(E22))
import augmented_pipeline as aug
from augmentation_parameters import KEYS

REF='experiment23c-s42-20261228T133317Z'
SEG='approach-b-tuned-s42-20261229T204039Z'
MASKDIR=ROOT/'Results'/SEG
REFDIR=ROOT/'Results'/REF
CODE={
 AB/'mask_io.py':'296e32269e7d96676999359eb9c62b1065375929eabcef23f9b11a370cd0428a',
 E22/'augmented_pipeline.py':'b950d3362164fc97467fefe7457b27a6f70d7f005308a8b246b0944e135a05fc',
 E22/'augmentation_parameters.py':'497e0ef1542deaa1c79d47daf425860f4e4ec77436a7837415fd4bfff89e9957',
 REFDIR/'settings.json':'f36c7e161036e462dc00d3b841c585ef699980c8b184fd9978ce5d29a7aa6307',
 MASKDIR/'masks.csv':'cd3e803237a6b0126e8b4cc58ef241f17d22fb22a70bc74177fde000c5843884'}
def js(p):return json.loads(safe(p).read_bytes())

def use_mask(key,epoch):
    # A separate Bernoulli draw never consumes the augmentation or shuffle RNG.
    return hashlib.sha256(f'GoBreed|24b|42|{epoch}|{key}'.encode('ascii')).digest()[0]<128

def select(row,item,epoch,mode):
    if mode=='original':return 'original'
    if mode=='mixed':
        if item['method']=='miss' or not use_mask(row['sha256'],epoch):
            return 'original'
    return item['method']

class Views(source.GoBreedDataset):
    def __init__(self,split,records,mode):
        check((split,mode) in [('train','masked'),('train','mixed'),('val','masked'),('val','original')],'input policy')
        super().__init__(split)
        self.mode=mode
        self.items=[records[r['sha256']] for r in self.rows]
        for r,item in zip(self.rows,self.items,strict=True):
            check(all(r[k]==item[k] for k in ('relative_path','split','sha256','breed','split_group')),'mask mapping')
        self.missing=[i for i,item in enumerate(self.items) if item['method']=='miss' and mode=='masked']
        if split=='train':
            self.records=[v for v in m.table(aug.INDEX) if v['split']=='train']
            for r,v,t in zip(self.rows,self.records,self.targets,strict=True):
                check(r['sha256']==v['source_sha256'] and r['relative_path']==v['relative_path'] and int(v['class_id'])==t,'augmentation index')
        self.epoch=1

    def method(self,index):
        return select(self.rows[index],self.items[index],self.epoch,self.mode)

    def __getitem__(self,index):
        r,item=self.rows[index],self.items[index]
        method=self.method(index)
        if method=='miss':
            return torch.zeros((3,224,224)),self.targets[index],False,index,0,0
        rgb=m.open_photo(self.directory,r,source.ROTATIONS)
        if method!='original':
            p=safe(MASKDIR/'masks'/item['file'])
            raw=p.read_bytes()
            check(item['file']==r['sha256']+'.png' and hashlib.sha256(raw).hexdigest()==item['mask_sha256'],'mask bytes')
            with Image.open(io.BytesIO(raw)) as mask:
                rgb=m.composite(rgb,mask)
        flags=0
        if self.split=='train':
            v=aug.draw(aug.CFG,self.records[index],self.epoch)
            flags=sum(1<<j for j,k in enumerate(KEYS) if k in v['active'])
        x=aug.render(rgb,self.records[index],v)[0] if flags else source.preprocess(rgb)
        return x,self.targets[index],True,index,int(method!='original'),flags

def loader(split,records,mode):
    return DataLoader(Views(split,records,mode),batch_size=32,shuffle=split=='train',num_workers=2,
                      persistent_workers=False,drop_last=False,generator=torch.Generator().manual_seed(42))

def setup(run):
    match=re.fullmatch(r'experiment24([ab])-s42-[0-9]{8}T[0-9]{6}Z',run)
    check(match and Path.cwd()==ROOT==Path('/home/user/codex-gpu/projects/GoBreed') and Path(sys.prefix)==ROOT/'.venv','run environment')
    a=match[1]=='a'
    for p,s in CODE.items():check(sha(p)==s,str(p))
    m.project(SEG)
    ss=js(MASKDIR/'segmentation.json')
    check(ss['rule']==m.RULE and ss['weights']['rf']==m.TUNED_SHA and ss['masks_sha256']==sha(MASKDIR/'masks.csv')
          and ss['test_images_used']==ss['validation_overlap']==0 and ss['segmentation_epoch']==6,'segmenter')
    records={r['sha256']:r for r in m.table(MASKDIR/'masks.csv')}
    check(len(records)==3533 and m.stats(records.values())==ss['counts'] and
          ss['counts']=={'train':{'rf':2918,'yolo':1,'miss':9},'val':{'rf':596,'yolo':3,'miss':6}},'counts')
    for h,item in records.items():
        if item['method']!='miss':
            check(item['file']==h+'.png' and sha(MASKDIR/'masks'/item['file'])==item['mask_sha256'],'mask sha')
    cfg=js(REFDIR/'settings.json')
    check(cfg['experiment']=='23.c' and cfg['weighting']['power']==.75 and cfg['seed']==42,'weight plan')
    ref=settings.load_config()
    for k in ('seed','model','loader','optimizer','schedule','early_stopping','checkpoint'):
        check(cfg[k]==ref[k],k)
    check(aug.CFG['augmentation']==cfg['augmentation'] and aug.base is source,'same augmentation')
    for p in [REFDIR,MASKDIR]:
        v=js(p/'verified.json')
        check(v['status']=='PASS' and v['initial_head_sha256']==HEAD_HASH and not v['test_images_used'],'reference')
    mode,validation=('masked','masked') if a else ('mixed','original')
    train=loader('train',records,mode)
    val=loader('val',records,validation)
    audit_data(train,val)
    counts=Counter(r['breed'] for r in train.dataset.rows)
    freq=[counts[b] for b in cfg['data']['classes']]
    check(freq==cfg['weighting']['training_counts']==[332,1447,410,183,556] and
          all(abs(w-(2928/(5*n))**.75)<1e-12 for w,n in zip(cfg['loss']['class_weights'],freq,strict=True)),'weights')
    th={r['sha256'] for r in train.dataset.rows}
    pool=m.table(m.RF_CODE/'folds.csv')
    check(len(pool)==250 and all(r['sha256'] in th for r in pool),'segmentation pool')
    cfg.update(experiment='24.'+match[1],name='Weighted augmented '+mode+' training',reference=REF,mask_run=SEG)
    cfg['data'].update(segmentation=True,training_view=mode,validation_view=validation,alternate_evaluation='original' if a else 'masked',
                       unavailable_train='skip loss, retain order' if a else 'original',
                       unavailable_val='abstain, count as error' if a else 'all original',
                       eligible_mask_probability=1.0 if a else 0.5,mask_index_sha256=ss['masks_sha256'],
                       mask_source=ss['weights']['rf'],mask_rule='largest cow at 0.50, then confidence, YOLO if no RF mask',
                       sampling_key=None if a else 'sha256(GoBreed|24b|42|{epoch}|{source_sha256}) first byte < 128')
    cfg['augmentation']['validation']='unaugmented '+validation
    cfg['augmentation']['no_op']='preprocess chosen view without augmentation'
    # Check the real loader paths before updating any parameters.
    plain=aug.TrainingViews()
    for j in [0,16,332,1100,1940,2400,2600,2927]+[i for i,v in enumerate(train.dataset.items) if v['method']=='miss']:
        ds=train.dataset
        x,y,ok,i,masked,flags=ds[j]
        check(i==j and x.shape==(3,224,224) and torch.isfinite(x).all(),'train smoke')
        if ok and not masked:check(torch.equal(x,plain.inspect(j)[0]),'original augmentation differs')
        if not ok:check(a and j in ds.missing,'omission')
    for i in [0,55,188,301,407,533,604]+[i for i,v in enumerate(val.dataset.items) if v['method']=='miss']:
        ds=val.dataset
        x,y,ok,j,masked,flags=ds[i]
        check(not flags and i==j,'validation augmentation')
        ref_tensor=m.masked(ds.directory,ds.rows[i],source.ROTATIONS,MASKDIR,ds.items[i],source) if a else source.GoBreedDataset.inspect(ds,i)[0]
        check((not ok and ref_tensor is None) or (ok and torch.equal(x,ref_tensor)),'replay validation')
    return cfg,train,val,records
