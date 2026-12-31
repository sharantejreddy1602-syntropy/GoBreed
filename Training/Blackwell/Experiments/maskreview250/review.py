"""Read and audit GoBreed mask proposals. Coordinates follow the source photograph."""
from pathlib import Path
import hashlib,io,csv,zipfile,json,cv2,os,numpy as np
from collections import Counter,defaultdict
cv2.setNumThreads(1)
E=Path(__file__).resolve().parent
B=E.parents[1]
V=B/'Results/maskreview250-20261229'
if os.name=='nt':
    assert B==Path('C:/GoBreed/Training/Blackwell')
    D=B.parents[1]/'Working Split'
else:
    assert B==Path('/home/user/codex-gpu/projects/GoBreed')
    D=B/'Dataset/Working Split'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def file(p):
    assert p.resolve()==p and '..' not in p.parts
    return p.read_bytes()
def save(p,raw):
    if type(raw)==str:raw=raw.encode()
    assert p.is_relative_to(V) and p.resolve()==p and '..' not in p.parts
    p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():
        with p.open('xb') as f:f.write(raw)
    assert file(p)==raw,p
def pretty(o):return json.dumps(o,ensure_ascii=True,allow_nan=False,indent=1)+'\n'
def tocsv(rows):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()
def rawzip(f):
    p=V/f
    assert p.resolve()==p
    return zipfile.ZipFile(p)
inputs=rawzip('inputs.zip')
info=json.loads(inputs.read('index.json'))
assert sha(file(V/'inputs.zip'))=='d4cf46d22c46e848a95b020d3680bc7b5b03a6cf7245fefffc1a70d0ef28c026'
assert sha(file(D/'manifest.csv'))=='42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4'
train={r['sha256']:r for r in csv.DictReader(io.StringIO(file(D/'manifest.csv').decode('utf-8-sig'))) if r['split']=='train'}
assert len(info)==250 and all(r['sha256'] in train and train[r['sha256']]['relative_path']==r['relative_path'] for r in info)
sam=rawzip('sam.zip')
assert sha(file(V/'sam.zip'))=='64e9d9e5a13345069166bcf6aff54fc09df28ac862be96a5e9551ce0aea0d23a'
slog=json.loads(sam.read('log.json'))
def img(r):
    p=D/r['relative_path']
    assert p.is_relative_to(D/'train')
    raw=file(p)
    assert sha(raw)==r['sha256']
    return cv2.imdecode(np.frombuffer(raw,np.uint8),1)
def mat(z,key):
    a=cv2.imdecode(np.frombuffer(z.read(key+'.png'),np.uint8),0)
    return a>0
def png(a):
    ok,raw=cv2.imencode('.png',a.astype(np.uint8)*255,[cv2.IMWRITE_PNG_COMPRESSION,4])
    assert ok
    return raw.tobytes()
def write(z,name,raw):
    zi=zipfile.ZipInfo(name,(2026,12,29,0,0,0))
    zi.create_system=3
    zi.external_attr=0o100644<<16
    z.writestr(zi,raw)
def bbox(m):
    return list(cv2.boundingRect(m.astype('uint8')))
def iou(a,b):
    return float(np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b)))
def similar(a,b):
    return float(np.count_nonzero(a&b)/max(1,min(int(a.sum()),int(b.sum()))))
def band(mask,n):
    return cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((n,n),np.uint8))>0
def tidy(a):
    b=a.astype('uint8')
    area=int(b.sum())
    for color,fac in [(1,.00012),(0,.0003)]:
        _,labels,stats,_=cv2.connectedComponentsWithStats((b==color).astype('uint8'),connectivity=8)
        drop=stats[:,4]<=min(80,max(2,int(area*fac)))
        drop[0]=False
        if color==0:
            for side in [labels[0,:],labels[-1,:],labels[:,0],labels[:,-1]]:drop[side]=False
        b[drop[labels]]=1-color
    return b>0
def box_xyxy(a):
    x,y,w,h=bbox(a)
    return [x,y,x+w,y+h]
def refine(key,orig,im,aux=[]):
    a,b=[mat(sam,key+'-'+str(j)) for j in (0,1)]
    x0,y0,x1,y1=box_xyxy(orig|a|b)
    s=np.s_[max(0,y0-8):y1+8,max(0,x0-8):x1+8]
    u,v,o,m=a[s],b[s],orig[s],im[s]
    ia,ib,ab=iou(o,u),iou(o,v),iou(u,v)
    ys=[y[s] for y in aux if np.count_nonzero(y[s]&o)>0]
    alt=max(ys,key=lambda mask:iou(o,mask),default=None)
    ya=0. if alt is None else iou(o,alt)
    # Use local image gradients to break ties between the two scales.
    gray=cv2.cvtColor(m,cv2.COLOR_BGR2GRAY)
    gray=cv2.GaussianBlur(gray,(3,3),.65)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0); gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    grad=np.minimum(cv2.magnitude(gx,gy),255.)
    def edge(msk):
        bd=band(msk,3)
        return float(grad[bd].mean()) if bd.any() else 0.
    def quality(msk,j,k):
        entry=slog[key+'-'+str(j)]
        return edge(msk)/190+k*.53+(.24*iou(alt,msk) if ya>.44 else 0)-.15*entry['missing']-.12*entry['spill']
    qa=quality(u,0,ia)
    qb=quality(v,1,ib)
    best,which=(u,'context') if qa>qb else (v,'close')
    match=iou(best,o)
    if ab>=.75 and match>=.54:
        d=best
        label=which
        if edge(best)<edge(o)*.83 and match<.8:
            d=(u&v)|(o&(u|v));label='consensus'
    elif match>.755 and edge(best)>=.92*edge(o):
        d=best;label=which
    elif ab>.49 and max(ia,ib)>.51:
        d=(u&v)|(o&(u|v));label='consensus'
    else:
        d=o;label='retain'
    if not d.any() or iou(d,o)<.50:
        d=o;label='retain'
    clean=tidy(d)
    result=np.zeros_like(orig)
    result[s]=clean
    return result,dict(variant=label,context_iou=round(ia,5),close_iou=round(ib,5),cross_scale_iou=round(ab,5),
            cross_model_iou=round(ya,5),source_area=int(o.sum()),new_area=int(clean.sum()),retention=round(iou(o,clean),5),
            edge_before=round(edge(o),2),edge_after=round(edge(clean),2))
def evaluate():
    buf=io.BytesIO()
    metrics={}
    with zipfile.ZipFile(buf,'w') as z:
        for rec in info:
            i=rec['i']
            im=img(rec)
            aux=[mat(inputs,a['name'][:-4]) for a in rec['secondary']]
            for item in rec['originals']+rec['proposals']:
                key=item['name']
                before=mat(inputs,key)
                assert before.shape==(rec['h'],rec['w']) and before.any()
                if key+'-0' in slog:
                    m,metrics[key]=refine(key,before,im,aux)
                else:m=before
                write(z,key+'.png',png(m))
            if i%50==0:print('checked',i,flush=True)
        write(z,'metrics.json',pretty(metrics).encode())
    save(V/'prelim.zip',buf.getvalue())
    save(V/'candidate_metrics.csv',tocsv([dict(key=k,**v) for k,v in metrics.items()]))
    print(Counter(v['variant'] for v in metrics.values()))
    print('weak agreement',[(k,round(t['retention'],2)) for k,t in metrics.items() if max(t['context_iou'],t['close_iou'])<.68 and int(k[-2:])<20])
if __name__=='__main__':evaluate()
