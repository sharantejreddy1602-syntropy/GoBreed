"""Independently check Experiment 25 geometry using local mask rows and columns only."""
import hashlib,io,csv,sys,json,statistics as st
from pathlib import Path as P
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
HERE=P(__file__).resolve().parent
ROOT=HERE.parents[1]
assert ROOT==P('C:/GoBreed/Training/Blackwell')
MASKS=ROOT/'Results/approach-b-tuned-s42-20261229T204039Z'
def read(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def sha(blob):return hashlib.sha256(blob).hexdigest()
def measure(r):
    if r['method']=='miss':
        assert not r['file']
        return None
    p=MASKS/'masks'/r['file']
    assert p.resolve()==p and r['file']==r['sha256']+'.png'
    blob=p.read_bytes()
    assert sha(blob)==r['mask_sha256']
    with Image.open(io.BytesIO(blob)) as mask:
        assert mask.size==(int(r['width']),int(r['height'])) and mask.mode=='L'
        X,Y=mask.getprojection()
        w,h=mask.size
        left,top=X.index(1),Y.index(1)
        right,bottom=w-X[::-1].index(1),h-Y[::-1].index(1)
        mw,mh=right-left,bottom-top
        dx,dy=int(mw*.1+.5),int(mh*.1+.5)
        cw,ch=mw+dx*2,mh+dy*2
        xo,yo=left-dx,top-dy
        assert mask.histogram()[255]==int(r['pixels'])>0
        assert mask.crop((xo,yo,xo+cw,yo+ch)).histogram()[255]==int(r['pixels'])
        longest=max(cw,ch)
        rw,rh=[max(1,(224*x+longest//2)//longest) for x in (cw,ch)]
        return dict(relative_path=r['relative_path'],sha256=r['sha256'],split=r['split'],breed=r['breed'],
                   left=left,top=top,right=right,bottom=bottom,margin_x=dx,margin_y=dy,width=cw,height=ch,
                   resized_width=rw,resized_height=rh,needs_padding=int(xo<0 or yo<0 or xo+cw>w or yo+ch>h),
                   scale_vs_full=max(w,h)/longest)
def verify():
    assert sha((MASKS/'masks.csv').read_bytes())=='cd3e803237a6b0126e8b4cc58ef241f17d22fb22a70bc74177fde000c5843884'
    allrows=read(MASKS/'masks.csv')
    assert Counter(r['split'] for r in allrows)=={'train':2928,'val':605}
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=[r for r in pool.map(measure,allrows) if r is not None]
    assert len(rows)==3518
    for split in ['train','val']:
        sub=[r for r in rows if r['split']==split]
        print(split,len(sub),'padded',sum(r['needs_padding'] for r in sub),'median scale',st.median(r['scale_vs_full'] for r in sub))
    return rows
if __name__=='__main__':
    rows=verify()
    p=HERE/'geometry_check.csv'
    assert p.resolve()==p
    if not p.exists():
        with p.open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    assert read(p)==[{k:str(v) for k,v in r.items()} for r in rows]
    print('Geometry validated',sha(p.read_bytes()))
