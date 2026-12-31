"""Build the reviewed image selection and lossless per-animal draft labels. Run offline."""
from pathlib import Path
import csv,hashlib,json,io,os,zipfile,sys,math
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
B=HERE.parents[1]
if os.name=='nt':
    assert B==Path('C:/GoBreed/Training/Blackwell')
    SOURCE=B.parents[1]/'Working Split'
else:
    assert B==Path('/home/user/codex-gpu/projects/GoBreed')
    SOURCE=B/'Dataset/Working Split'
RUN=B/'Results/multi200-20261229'
DEST=RUN/'GoBreed-Multi200'
PILOT=B/'Experiments/segmentation50/review-sample.csv'
PICKS={"Bargur":[74,158,26,323,136,250,126,104,236,277,214,46,328,60,37,324,174,172,6,178,121,248,254,67,222,142,278,196,244,261,299,282,34,73,307,294,224,218,285,159],"Gir":[747,353,675,953,803,417,1755,880,954,1760,990,564,705,834,1602,839,1774,465,933,447,894,958,1381,812,741,350,662,938,413,955,1035,565,1727,795,641,865,1513,1598,1384,572],"Hallikar":[2176,2179,2026,2041,1788,2051,2034,2053,2029,1858,1943,1929,1974,1968,2160,2174,2044,2031,2058,2033,1873,1845,1867,2063,2035,2154,2061,2055,1995,2062,1814,1981,2151,2186,2146,2180,1838,2159,2171,2181],"Ongole":[2200,2201,2202,2203,2206,2212,2213,2214,2215,2221,2222,2237,2238,2239,2241,2242,2243,2244,2245,2246,2248,2302,2303,2304,2305,2306,2307,2309,2319,2320,2321,2325,2326,2327,2334,2339,2344,2370,2331,2343],"Tharparkar":[2866,2579,2394,2636,2509,2892,2927,2904,2920,2898,2836,2393,2887,2681,2496,2881,2577,2893,2859,2897,2555,2876,2815,2919,2395,2640,2498,2575,2877,2571,2921,2837,2504,2648,2572,2780,2771,2635,2607,2845]}
def digest(data):
    return hashlib.sha256(data).hexdigest()
def read(p):
    assert p.resolve()==p and '..' not in p.parts
    return p.read_bytes()
def rows(p):
    return list(csv.DictReader(io.StringIO(read(p).decode('utf-8-sig'),newline='')))
def put(f,b):
    if isinstance(b,str):
        b=b.encode('utf8')
    p=RUN/f
    assert p.resolve()==p and p.is_relative_to(RUN) and '..' not in p.parts
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with p.open('xb') as h:h.write(b)
    assert read(p)==b, p
def save(f,b):
    put(DEST.name+'/'+f,b)
def pretty(x):
    return json.dumps(x,indent=2,ensure_ascii=True,allow_nan=False)+'\n'
def csvfile(x):
    h=io.StringIO(newline='')
    writer=csv.DictWriter(h,fieldnames=list(x[0]))
    writer.writeheader()
    writer.writerows(x)
    return h.getvalue()
def rle(a):
    flat=a.reshape(-1,order='F')
    flips=np.flatnonzero(flat[1:]!=flat[:-1])+1
    counts=np.diff(np.r_[0,flips,len(flat)]).tolist()
    if flat[0]:counts.insert(0,0)
    return dict(size=list(a.shape),counts=counts)
def decode(seg):
    lens=seg['counts']
    return np.repeat(np.arange(len(lens))%2,lens).reshape(seg['size'],order='F').astype(bool)
def selected(i,data):
    model='yolo' if i==2331 else 'rf'
    r=data[model][i]
    props=r['cows']
    if i==2343:
        # Cow with calf. Exclude the three proposals that merge them.
        chosen=[x for x in props if x['id'] in (0,1)]
    else:
        chosen=sorted([x for x in props if x['score']>=.5 and
                       x['area']>=.001*r['width']*r['height']],key=lambda z:z['area'],reverse=True)
        if i in (2201,2202,2206,2221,2222,1838):
            chosen=chosen[:2]
    return model,r,chosen
def create():
    meta=json.loads(read(RUN/'inference.json'))
    assert meta['training_only'] and not meta['test'] and not meta['validation']
    assert digest(read(SOURCE/'manifest.csv'))==meta['manifest']=='42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4'
    assert digest(read(PILOT))==meta['sources'][PILOT.name]=='cf31d14d2258ea6e6dad530c4b8190633bf240dce8930fce0bfa7b82ae1163ce'
    assert digest(read(HERE/'instances.py'))==meta['sources']['instances.py']
    pilot=rows(PILOT)
    old={r['sha256'] for r in pilot}
    allrows=rows(SOURCE/'manifest.csv')
    train=[r for r in allrows if r['split']=='train']
    prior=[r for r in train if r['sha256'] in old]
    assert len(prior)==len(old)==50 and len(train)==2928
    zs,db={},{}
    for k in ['rf','yolo']:
        path=RUN/(k+'.zip')
        assert digest(read(path))==meta[k]['sha256']
        zs[k]=zipfile.ZipFile(path)
        db[k]={r['i']:r for r in json.loads(zs[k].read('records.json'))}
        assert len(db[k])==2878 and all(train[i-1]['sha256']==r['sha'] and r['sha'] not in old for i,r in db[k].items())
    ids=sorted(i for l in PICKS.values() for i in l)
    active=[train[i-1] for i in ids]
    assert len(set(ids))==len(ids)==200
    assert all(len(a)==40 and all(train[i-1]['breed']==b for i in a) for b,a in PICKS.items())
    for k in ('sha256','pixel_sha256','canonical_sha256'):
        assert len({r[k] for r in prior+active})==250,k
    for k in ('sha256','pixel_sha256','canonical_sha256','animal_id','split_group','keep_together'):
        x={r[k] for r in active+prior if r[k]}
        assert x.isdisjoint({r[k] for r in allrows if r['split']!='train' and r[k]}),k
    images,annotations,photos,masks=[],[],[],[]
    max_ioa=0.
    for idx,i in enumerate(ids,1):
        r=train[i-1]
        path=SOURCE/r['relative_path']
        assert path.is_relative_to(SOURCE/'train') and r['split']=='train'
        content=read(path)
        model,record,props=selected(i,db)
        assert digest(content)==record['sha']==r['sha256'] and len(props)>=2
        w,h=record['width'],record['height']
        with Image.open(io.BytesIO(content)) as image:
            assert image.format=='JPEG' and image.getexif().get(274,1)==1 and image.size==(w,h),(i,image.format,image.size)
            image.verify()
        filename=f'{idx:03d}.jpg'
        save('images/'+filename,content)
        images.append(dict(id=idx,file_name=filename,width=w,height=h))
        photos.append(dict(image_id=idx,file='images/'+filename,source_breed=r['breed'],instances=len(props),
            split='train',split_group=r['split_group'],animal_id=r['animal_id'],keep_together=r['keep_together'],
            source_path=r['relative_path'],sha256=r['sha256'],width=w,height=h,
            train_index=i,mask_model=model,draft='yes'))
        used=[]
        for n,d in enumerate(props,1):
            annid=len(annotations)+1
            raw=zs[model].read(d['file'])
            assert digest(raw)==d['sha']
            with Image.open(io.BytesIO(raw)) as img:
                assert img.mode=='L' and img.size==(w,h)
                pixels=np.asarray(img)
                assert np.all((pixels==255)|(pixels==0))
                a=pixels>0
            area=int(a.sum())
            assert area==d['area'] and 0<area<w*h
            ys,xs=np.nonzero(a)
            box=[int(xs.min()),int(ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)]
            assert box==d['box']
            for other in used:
                ioa=float(np.count_nonzero(a&other)/min(area,int(other.sum())))
                assert ioa<.5,(i,ioa)
                max_ioa=max(max_ioa,ioa)
            used.append(a)
            seg=rle(a)
            assert np.array_equal(decode(seg),a)
            annotations.append(dict(id=annid,image_id=idx,category_id=1,iscrowd=0,
                                   bbox=box,area=area,segmentation=seg))
            maskfile=f'masks/{idx:03d}-{n:02d}.png'
            masks.append(dict(image_id=idx,annotation_id=annid,instance=n,category='cattle',file=maskfile,
                 width=w,height=h,pixels=area,model=model,model_score=d['score'],
                 proposal=d['file'],sha256=d['sha'],status='AI-screened draft'))
            save(maskfile,raw)
    assert len(masks)==len(annotations) and len(images)==len(photos)==200
    assert len(set(r['sha256'] for r in masks))==len(masks)
    coco=dict(info=dict(description='GoBreed Multi200. Automatic instance masks for review. Training photos only.'),
              images=images,annotations=annotations,categories=[dict(id=1,name='cattle',supercategory='animal')])
    save('annotations/instances.json',json.dumps(coco,separators=(',',':'))+'\n')
    save('photos.csv',csvfile(photos))
    save('masks.csv',csvfile(masks))
    counts={}
    for b in PICKS:
        part=[x for x in photos if x['source_breed']==b]
        counts[b]=dict(images=len(part),groups=len({x['split_group'] for x in part}),masks=sum(x['instances'] for x in part))
    g={r['split_group'] for r in active}
    pg={r['split_group'] for r in prior}
    audit=dict(draft=True,images=len(photos),masks=len(masks),source_split='train',source_groups=len(g),
               previous_50_overlap=0,previous_50_shared_groups=sorted(g&pg),
               combined_distinct_photos=250,combined_source_groups=len(pg|g),by_source_breed=counts,
               instances_per_image=dict(sorted(Counter(r['instances'] for r in photos).items())),
               counts_by_model=dict(Counter(r['model'] for r in masks)),max_fraction_of_smaller_mask_overlapped=max_ioa,
               validation_images_read=0,test_images_read=0,source_assignments_changed=False,
               original_photo_bytes_verified=True,model_mask_bytes_verified=True,
               masks_binary=True,rle_roundtrip_verified=True,hand_edited_masks=0,human_review=False,
               model_training_started=False,split_manifest=meta['manifest'],source_run=meta['run'])
    save('audit.json',pretty(audit))
    print(pretty(audit))
if __name__=='__main__':
    os.umask(0o077)
    assert not sys.flags.optimize
    create()
