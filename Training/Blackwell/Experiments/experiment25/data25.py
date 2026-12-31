"""Single-variable change to Experiment 24.a. Crop the selected animal with a 10% margin."""
from pathlib import Path
import sys,json,re,statistics,time,hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREV=ROOT/'Experiments/experiment24'
sys.path[:0]=[str(HERE),str(PREV)]
import crop25 as cg
import views24 as old
from views24 import m,source,aug,KEYS,settings,torch,safe,check,sha,audit_data,js
from torch.utils.data import DataLoader

REF='experiment24a-s42-20261230T072518Z'
REFDIR=ROOT/'Results'/REF
MASKS=old.MASKDIR/'masks'
CODE={**old.CODE,
      PREV/'views24.py':'6cc9407f44c7adba1b51e0f868c3997da285e60f51012dfca779c13ad1c04a00',
      PREV/'train24.py':'fa13b812dde373d9bf011dca10f0198ba75b0fcfcb75ab2410ed257a730fbe65',
      REFDIR/'settings.json':'6fdf76ffecf02a591d32887ce76b142b38a023a7ca72a34785a86ab2c1d6850d',
      REFDIR/'verified.json':'9ef78dc150209f86993898649d6fa564646d76c0b842b047b19b34b44b5ac6ab'}

def inspect(pair):
    row,item=pair
    r={k:item[k] for k in ('relative_path','sha256','split','breed','split_group','method','pixels','mask_sha256')}
    r.update(photo_width=item['width'],photo_height=item['height'])
    if item['method']=='miss':
        check(not item['file'],'missing record')
        return None
    rgb=m.open_photo(m.SPLIT,row,source.ROTATIONS)
    mask=cg.read_mask(MASKS,item)
    g,photo=cg.verify(rgb,mask,item)
    check(photo.width*photo.height>0 and max(g['resized_width'],g['resized_height'])==224,'fit')
    r.update(g)
    return r

class Cropped(old.Views):
    def __init__(self,split,records,geometry):
        super().__init__(split,records,'masked')
        self.geo=[geometry.get(r['sha256']) for r in self.rows]
        for i,g in enumerate(self.geo):
            check((g is None)==(i in self.missing),'crop coverage')
            if g is not None and split=='train':
                # Retain the source key for augmentation; only recompute geometry-dependent fit.
                record=self.records[i]
                for k in ('width','height','resized_width','resized_height'):
                    record[k]=str(g[k])
    def __getitem__(self,i):
        if self.geo[i] is None:
            return torch.zeros((3,224,224)),self.targets[i],False,i,0,0
        r,item=self.rows[i],self.items[i]
        rgb=m.open_photo(self.directory,r,source.ROTATIONS)
        mask=cg.read_mask(MASKS,item)
        img=cg.crop(rgb,mask,self.geo[i])
        flags=0
        if self.split=='train':
            rec=self.records[i]
            v=aug.draw(aug.CFG,rec,self.epoch)
            flags=sum(1<<j for j,k in enumerate(KEYS) if k in v['active'])
        x=aug.render(img,rec,v)[0] if flags else source.preprocess(img)
        return x,self.targets[i],True,i,1,flags

def setup(run):
    check(re.fullmatch(r'experiment25-s42-\d{8}T\d{6}Z',run),'run ID')
    check(HERE==ROOT/'Experiments/experiment25' and ROOT==Path.cwd(),'private project')
    for p,d in CODE.items():check(sha(p)==d,str(p))
    cfg,reftrain,refval,records=old.setup(REF)
    check(cfg==js(REFDIR/'settings.json') and js(REFDIR/'verified.json')['best_replayed'],'24.a contract')
    check(tuple(m.RULE['background_rgb'])==cg.BG,'neutral fill')
    sources=[(r,records[r['sha256']]) for dl in (reftrain,refval) for r in dl.dataset.rows]
    print('Checking all 3,518 crops against masked originals before training',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        checked=[r for r in pool.map(inspect,sources) if r is not None]
    geometry={r['sha256']:r for r in checked}
    count=Counter(x['split'] for x in checked)
    check(len(geometry)==3518 and count=={'train':2919,'val':599},'crop counts')
    def loader(s):
        return DataLoader(Cropped(s,records,geometry),batch_size=32,shuffle=s=='train',num_workers=2,
                          persistent_workers=False,drop_last=False,generator=torch.Generator().manual_seed(42))
    train,val=loader('train'),loader('val')
    audit_data(train,val)
    for ds,prior in ((train.dataset,reftrain.dataset),(val.dataset,refval.dataset)):
        check(ds.rows==prior.rows and ds.missing==prior.missing,'same photo memberships')
        for i in sorted(set(list(range(0,len(ds),59))+ds.missing)):
            x,t,keep,j,view,flags=ds[i]
            check(i==j and t==ds.targets[i] and keep==bool(view) and x.shape==(3,224,224) and torch.isfinite(x).all().item(),'preprocess')
            if not keep:continue
            if ds.split=='train':
                check(aug.draw(aug.CFG,ds.records[i],1)['active']==aug.draw(aug.CFG,prior.records[i],1)['active'],'augmentations')
            else:
                check(not flags,'validation must be fixed')
                rgb=m.open_photo(m.SPLIT,ds.rows[i],source.ROTATIONS)
                mask=cg.read_mask(MASKS,ds.items[i])
                padded=cg.verify(rgb,mask,ds.items[i])[1]
                check(torch.equal(x,source.preprocess(padded)),'validation sample')
    info=dict(status='PASS',source=REF,mask_run=old.SEG,counts=dict(count),test_images_used=0,
              missing_train=len(train.dataset.missing),missing_val=len(val.dataset.missing),
              all_mask_pixels_retained=True,rule=cg.RULE,
              pads={s:sum(r['needs_padding'] for r in checked if r['split']==s) for s in count},
              median_scale={s:statistics.median(r['scale_vs_full'] for r in checked if r['split']==s) for s in count})
    cfg.update(experiment='25',name='Masked animal crop with 10% margins',reference=REF)
    cfg['data'].update(geometry='selected mask bounding box + 10% per side, bicubic fit, centered padding',crop=cg.RULE)
    check(cfg['augmentation']==js(REFDIR/'settings.json')['augmentation'],'augmentation recipe')
    print('CROP PASS',info['counts'],'boundary padding',info['pads'],'median scale vs full',info['median_scale'],flush=True)
    return cfg,train,val,records,checked,info
