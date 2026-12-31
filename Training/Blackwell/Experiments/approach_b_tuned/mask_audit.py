"""Check the two automatic mask runs, including local binary pixels. No test photos."""
from pathlib import Path
import csv,io,sys,json,hashlib,re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageChops
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compare as c
import mask_io as m

def save(p,data):
    assert p.resolve()==p and p.parent.parent==m.ROOT/'Results'
    if isinstance(data,str):
        data=data.encode('utf-8')
    if not isinstance(data,bytes):
        data=c.as_bytes(data)
    if not p.exists():
        with p.open('xb') as f:
            f.write(data)
    assert p.read_bytes()==data,p

def binary(folder,row):
    if row['method']=='miss':
        assert not row['file'] and int(row['pixels'])==0
        return None
    assert row['file']==row['sha256']+'.png'
    p=folder/'masks'/row['file']
    assert p.resolve()==p
    blob=p.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==row['mask_sha256']
    with Image.open(io.BytesIO(blob)) as im:
        assert im.size==(int(row['width']),int(row['height'])) and im.mode=='L'
        hist=im.histogram()
        assert hist[255]==int(row['pixels'])>0 and not sum(hist[1:255])
        return im.convert('1')

def paths(tag):
    assert re.fullmatch('approach-b-tuned-s42-[0-9]{8}T[0-9]{6}Z',tag)
    old,new=[m.ROOT/'Results'/t for t in [m.ORIGINAL_B,tag]]
    assert new.resolve()==new and old.resolve()==old
    return old,new

def run(tag):
    old,new=paths(tag)
    manifest=m.ROOT.parents[1]/'Working Split/manifest.csv'
    if not manifest.is_file():
        manifest=m.SPLIT/'manifest.csv'
    dat=[r for r in m.table(manifest) if r['split'] in ('train','val')]
    src=c.js(new/'segmentation.json')
    assert src['weights']['rf']==m.sha(m.TUNED)==m.TUNED_SHA
    assert src['source_manifest_sha256']==m.sha(manifest)
    assert src['test_images_used']==0 and src['segmentation_epoch']==6
    a,b=[m.table(f/'masks.csv') for f in [old,new]]
    assert len(dat)==len(a)==len(b)==3533
    for f,rs in [(old,a),(new,b)]:
        assert c.js(f/'segmentation.json')['masks_sha256']==m.sha(f/'masks.csv')
        assert {p.name for p in (f/'masks').glob('*.png')}=={r['file'] for r in rs if r['file']}
    def audit(triplet):
        d,x,y=triplet
        ident={k:d[k] for k in ('split','breed','split_group','relative_path','sha256')}
        assert all(x[k]==y[k]==v for k,v in ident.items())
        assert all(x[k]==y[k] for k in ('width','height','clockwise'))
        l,r=binary(old,x),binary(new,y)
        match=''
        if l is not None and r is not None:
            inter=ImageChops.logical_and(l,r).histogram()[255]
            match=round(inter/(int(x['pixels'])+int(y['pixels'])-inter),6)
        return dict(**ident,original_method=x['method'],tuned_method=y['method'],
                    original_pixels=x['pixels'],tuned_pixels=y['pixels'],agreement=match)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pairs=list(pool.map(audit,zip(dat,a,b,strict=True)))
    res={}
    for split in ['train','val']:
        sub=[t for t in pairs if t['split']==split]
        res[split]=dict(transitions=dict(Counter(t['original_method']+'->'+t['tuned_method'] for t in sub)),
                        pairs_with_overlap_below_0_5=sum(t['agreement']!='' and t['agreement']<.5 for t in sub))
    save(new/'mask_pairs.csv',pairs)
    save(new/'mask_checks.json',dict(results=res,manifest_sha256=m.sha(manifest),mask_pairs_sha256=m.sha(new/'mask_pairs.csv'),
         note='Intersection over union between predictions measures agreement only. Neither mask is ground truth.',
         verified_pngs=[sum(bool(t['file']) for t in items) for items in [a,b]]))
    print(res)

if __name__=='__main__':
    run(sys.argv[1])
