"""Collect the saved training-only masks and candidate animals for the review."""
from pathlib import Path as P
from collections import Counter,defaultdict
import numpy as np,cv2,csv,io,zipfile,hashlib,json,os
cv2.setNumThreads(1)
ROOT=P('C:/GoBreed')
B=ROOT/'Training/Blackwell'
MULTI=B/'Results/multi200-20261229'
M=MULTI/'GoBreed-Multi200'
F=ROOT/'Training/segmentation/whole-body-50'
S=B/'Results/seg50-20261228T183134Z'
V=B/'Results/maskreview250-20261229'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def data(p):
    assert p.resolve()==p and p.is_relative_to(ROOT) and '..' not in p.parts
    return p.read_bytes()
def rows(p):return list(csv.DictReader(io.StringIO(data(p).decode('utf-8-sig'),newline='')))
def decode(raw):return cv2.imdecode(np.frombuffer(raw,np.uint8),0)>0
def store(z,n,raw):
    i=zipfile.ZipInfo(n,(2026,12,29,0,0,0))
    i.create_system=3
    i.external_attr=0o100644<<16
    z.writestr(i,raw)
def main():
    manifest=ROOT/'Working Split/manifest.csv'
    assert sha(data(manifest))=='42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4'
    train={r['sha256']:r for r in rows(manifest) if r['split']=='train'}
    assert sha(data(M/'masks.csv'))=='8f54482697a56d9beaa3f6ba7fee8c6675f13640406bf22654a2318cefd0454a'
    assert sha(data(M/'photos.csv'))=='cd9f0d7e4ca45f74a628fa75951325fbc3cc2ff8617f71594aadff84fa677326'
    assert sha(data(F/'selection.csv'))=='2ad7599f192a1445d480dad0fb29f397a3ba278a01588a62db2303ba3208bb95'
    flags={int(r['review_index']) for r in rows(MULTI/'pilot-multiple-candidates.csv')}
    assert len(flags)==19
    pics=rows(M/'photos.csv')
    anns=rows(M/'masks.csv')
    pilots=rows(F/'selection.csv')
    assert len(pics)==200 and len(anns)==503 and len(pilots)==50
    src,det,sm={},{},{}
    for k in ('rf','yolo'):
        path=MULTI/(k+'.zip')
        assert sha(data(path))==json.loads(data(MULTI/(k+'.json')))['sha256']
        src[k]=zipfile.ZipFile(path)
        det[k]={r['sha']:r['cows'] for r in json.loads(src[k].read('records.json'))}
        sm[k]={r['id']:[dict(score=x['score'],file=x['mask'],sha=x['sha256'],area=x['pixels']) for x in r['detections']
                       if x.get('pixels',0)>0 and x['label']=='cow'] for r in json.loads(data(S/k/'metrics.json'))['items']}
    info=[]
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for i in range(1,251):
            pilot=i>200
            if not pilot:
                a=pics[i-1]
                assert int(a['image_id'])==i
                key=a['sha256']
                entries=[r for r in anns if int(r['image_id'])==i]
                prior=[(data(M/r['file']),r['model'],r['sha256'],int(r['annotation_id'])) for r in entries]
            else:
                a=pilots[i-201]
                assert int(a['review_index'])==i-200
                key=a['photo_sha256']
                raw=data(F/'final'/a['name'])
                prior=[(raw,'pilot',sha(raw),0)]
            r=train[key]
            file=ROOT/'Working Split'/r['relative_path']
            assert file.is_relative_to(ROOT/'Working Split/train') and sha(data(file))==key
            w,h=int(r['width']),int(r['height'])
            record={k:r[k] for k in ['relative_path','sha256','split_group','breed','animal_id','keep_together']}
            record.update(i=i,w=w,h=h,flagged=pilot and i-200 in flags,originals=[],proposals=[],secondary=[])
            originals=[]
            for j,(raw,model,expected,index) in enumerate(prior,1):
                assert sha(raw)==expected
                m=decode(raw)
                assert m.shape==(h,w) and m.any()
                originals.append(m)
                name=f'{i:03d}-{j:02d}'
                store(z,name+'.png',raw)
                record['originals'].append(dict(name=name,sha=expected,model=model,annotation=index,area=int(m.sum())))
            union=np.logical_or.reduce(originals)
            extra=[]
            for k in ('rf','yolo'):
                ds=sm[k][i-200] if pilot else det[k][key]
                for item in sorted(ds,key=lambda r:(-r['score'],r['file'])):
                    raw=data(S/k/item['file']) if pilot else src[k].read(item['file'])
                    assert sha(raw)==item['sha']
                    m=decode(raw)
                    area=int(m.sum())
                    assert area==item['area'] and m.shape==union.shape
                    if area<max(35,w*h*.000065):continue
                    if k=='yolo' and not pilot and item['score']>=.4:
                        rec=dict(name='secondary/'+item['file'],score=item['score'])
                        store(z,rec['name'],raw)
                        record['secondary'].append(rec)
                    if np.count_nonzero(m&union)>area*.47:continue
                    if any(np.count_nonzero(m&n)>.45*min(area,sz) for n,sz in extra):continue
                    if item['score']<.40 and area<.002*w*h:continue
                    if len(extra)>=24:break
                    extra.append((m,area))
                    name=f'{i:03d}-{20+len(extra):02d}'
                    store(z,name+'.png',raw)
                    record['proposals'].append(dict(name=name,sha=sha(raw),area=area,score=item['score'],model=k,source=item['file']))
            info.append(record)
        assert len({x['sha256'] for x in info})==250 and sum(len(x['originals']) for x in info[:200])==503
        store(z,'index.json',json.dumps(info,ensure_ascii=True,indent=1).encode())
    assert V.resolve()==V and V.is_relative_to(B)
    V.mkdir(exist_ok=True)
    path=V/'inputs.zip'
    assert path.resolve()==path
    if not path.exists():
        with path.open('xb') as f:f.write(buf.getvalue())
    assert data(path)==buf.getvalue()
    print('INPUT',sha(data(path)),path.stat().st_size)
    for block in [info[:200],[x for x in info[200:] if x['flagged']],[x for x in info[200:] if not x['flagged']]]:
        print(len(block),'photos',sum(len(x['proposals']) for x in block),'possible additions',sum(bool(x['proposals']) for x in block),'photographs with proposals')
if __name__=='__main__':main()
