"""Select background-only rectangles deterministically, without consulting predictions."""
import io,sys,json,csv,hashlib
from pathlib import Path as P
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from PIL import Image,ImageOps,ImageDraw
cv2.setNumThreads(1)
study=P(__file__).resolve().parent
bw=study.parents[1]
root=bw.parents[1]
assert root==P('C:/GoBreed') and study==bw/'Experiments/background23c'
split=root/'Working Split'
sys.path.insert(0,str(bw/'Experiments/approach_b_tuned'))
import mask_io as m
out=bw/'Results/approach-b-tuned-s42-20261229T204039Z'
folder=bw/'Results/background23c-20261230T114324Z'
exc=folder/'exclusion'
def js(p):return json.loads(p.read_bytes())
def sha(data):return hashlib.sha256(data).hexdigest()
def once(p,data):
    assert p.resolve()==p and p.is_relative_to(folder)
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with p.open('xb') as f:f.write(data)
    assert p.read_bytes()==data
M={v['sha256']:v for v in m.table(out/'masks.csv')}
assert m.sha(split/'manifest.csv')=='42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4'
assert m.sha(out/'masks.csv')=='cd3e803237a6b0126e8b4cc58ef241f17d22fb22a70bc74177fde000c5843884'
V=[v for v in m.table(split/'manifest.csv') if v['split']=='val']
TR={v['sha256']:v for v in m.table(split/'manifest.csv') if v['split']=='train'}
U=js(exc/'checked.json')['records']
def frame(r):return m.open_photo(split,r,{r['sha256']:int(M[r['sha256']]['clockwise'])})
Dclasses=['Bargur','Gir','Hallikar','Ongole','Tharparkar']
def candidates(b):
    good=[i for i in m.table(out/'masks.csv') if i['split']=='train' and i['breed']==b and i['rf_count']=='1' and i['method']=='rf' and float(i['score'])>=.72]
    a=defaultdict(list)
    for i in sorted(good,key=lambda z:(float(z['coverage']),z['sha256'])):a[i['split_group']].append(i)
    top=[g[j] for j in range(10) for g in a.values() if len(g)>j]
    return top[:16]

def bestbox(arr):
    h,w=arr.shape
    pad=round(min(h,w)*.02)
    for n in [pad,2,0]:
        blocked=cv2.dilate(arr,np.ones((n*2+1,n*2+1),dtype=np.uint8)) if n else arr
        # Largest clear 4:3 region by integral image, center as tie breaker.
        ii=cv2.integral((blocked>0).astype(np.uint8))
        a,b=0,min(w//4,h//3)
        def clear(t):
            ww,hh=t*4,t*3
            return ii[hh:,ww:]+ii[:-hh,:-ww]==ii[:-hh,ww:]+ii[hh:,:-ww]
        while a<b:
            mid=(a+b+1)//2
            if clear(mid).any():a=mid
            else:b=mid-1
        if a:
            ww,hh=a*4,a*3
            ys,xs=np.nonzero(clear(a))
            sel=np.argmin((2*ys+hh-h)**2+(2*xs+ww-w)**2)
            y,x=int(ys[sel]),int(xs[sel])
            assert not blocked[y:y+hh,x:x+ww].any()
            return [x,y,x+ww,y+hh],n
    raise ValueError('no clear space')
def discover(pair):
    i,r=pair
    key=r['sha256']
    if M[key]['method']=='miss':return None
    assert r['split']=='val'
    p=exc/(key+'.png')
    assert m.sha(p)==U[key]['union_sha'] and U[key]['relative_path']==r['relative_path']
    with Image.open(p) as im:arr=np.array(im)
    assert int(np.count_nonzero(arr))==U[key]['union_pixels']
    box,pad=bestbox(arr)
    return dict(i=i,key=key,box=box,pad=pad)
def index():
    with ThreadPoolExecutor(max_workers=5) as e:
        rec=[q for q in e.map(discover,enumerate(V)) if q]
    assert len(rec)==599
    once(folder/'patch_candidates.json',json.dumps(rec,separators=(',',':')).encode())
    print('val patches',len(rec),'width percentiles',np.quantile([x['box'][2]-x['box'][0] for x in rec],[0,.05,.5,1]),'min buffer',min(x['pad'] for x in rec))
    def small(x):
        im=frame(V[x['i']])
        return im.crop(x['box']).resize((112,84),Image.Resampling.LANCZOS)
    with ThreadPoolExecutor(max_workers=4) as e:
        smalls=list(e.map(small,rec))
    for offset in range(0,len(rec),100):
        sheet=Image.new('RGB',(1130,990),'#16241d')
        draw=ImageDraw.Draw(sheet)
        for j,x in enumerate(rec[offset:offset+100]):
            a,b=j%10*113,j//10*99
            sheet.paste(smalls[j+offset],(a,b))
            draw.text((a+3,b+84),str(x['i']),fill='white')
        buf=io.BytesIO()
        sheet.save(buf,format='JPEG',quality=84)
        once(folder/'inspection'/('regions_%d.jpg'%(offset//100)),buf.getvalue())
    print('Inspection sheets ready')
if __name__=='__main__':index()
