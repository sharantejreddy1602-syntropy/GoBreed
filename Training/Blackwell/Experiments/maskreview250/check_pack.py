"""Read-only release checks. With --receive, save only an entirely verified private project ZIP."""
import io,sys,os,hashlib,csv,json,zipfile
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
R=Path(__file__).resolve().parents[2]
assert not sys.flags.optimize
remote=os.name!='nt'
assert R==(Path('/home/user/codex-gpu/projects/GoBreed') if remote else Path('C:/GoBreed/Training/Blackwell'))
D=(R/'Dataset' if remote else R.parents[1])/'Working Split'
dest=R/'Results/maskreview250-20261229'
name='GoBreed-Reviewed250'
fn=dest/(name+'.zip')
assert fn.resolve()==fn and dest.is_dir()
def sha(b):return hashlib.sha256(b).hexdigest()
def safe(p):
    assert p.resolve()==p and '..' not in p.parts
    return p.read_bytes()
def table(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def check(buf):
    z=zipfile.ZipFile(io.BytesIO(buf))
    assert z.testzip() is None
    def get(f):
        assert '..' not in f and not f.startswith(('/','\\')) and '\\' not in f
        return z.read(name+'/'+f)
    sums={s[66:]:s[:64] for s in get('SHA256SUMS.txt').decode().splitlines()}
    assert len(sums)+1==len(z.namelist())==len(set(z.namelist()))
    for k,h in sums.items():
        raw=get(k)
        assert sha(raw)==h
        if not remote:assert safe(dest/name/k)==raw
    if not remote:assert safe(dest/name/'SHA256SUMS.txt')==get('SHA256SUMS.txt')
    src=safe(D/'manifest.csv')
    assert sha(src)=='42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4'
    rows={a['sha256']:a for a in table(src) if a['split']=='train'}
    pilot=table(get('pilot_50.csv'))
    a=table(get('review_503.csv'))
    flagged=table(get('flagged_19.csv'))
    assert len(a)==503 and len(pilot)==50 and len(flagged)==19
    assert [x for x in pilot if int(x['originally_flagged'])]==flagged
    assert sum(int(x['additional_masks']) for x in flagged)==68 and all(int(x['additional_masks'])>=1 for x in flagged)
    assert [int(x['pilot_index']) for x in pilot if int(x['additional_masks']) and not int(x['originally_flagged'])]==[33]
    photos=table(get('photos.csv'))
    masks=table(get('masks.csv'))
    coco=json.loads(get('annotations/instances.json'))
    assert len(photos)==len(coco['images'])==len({r['sha256'] for r in photos})==250
    assert len(masks)==len(coco['annotations'])==len({r['sha256'] for r in masks})==685
    for t in a:
        row=masks[int(t['reviewed_annotation'])-1]
        assert row['image_id']==t['image_id'] and row['file']==t['reviewed_file'] and row['sha256']==t['reviewed_sha256']
    meta=json.loads(get('index.html').split(b'const records=')[1].split(b';\nconst $=')[0])
    assert len(meta)==250 and sum(len(r['old']) for r in meta)==553 and sum(len(r['a']) for r in meta)==685
    given=zipfile.ZipFile(dest/'inputs.zip')
    try:
        import pycocotools.mask as cm
    except ImportError:cm=None
    def decode(h,w,counts):
        v=np.array(counts,dtype=np.int64)
        assert v.sum()==w*h and v.min()>=0
        if cm:
            return cm.decode(cm.frPyObjects(dict(size=[h,w],counts=counts),h,w)).astype(bool)
        flat=np.zeros(h*w+1,'uint8')
        flat[np.cumsum(v)[:-1]]=1
        return np.bitwise_xor.accumulate(flat[:-1],dtype=np.uint8).reshape((w,h)).T>0
    j=0
    for i,(p,rec,y) in enumerate(zip(photos,meta,coco['images']),1):
        tr=rows[p['sha256']]
        assert tr['relative_path']==p['source_path'] and tr['split_group']==p['split_group']
        src=D/tr['relative_path']
        assert src.is_relative_to(D/'train') and safe(src)==get(p['file']) and sha(get(p['file']))==p['sha256']
        assert int(p['image_id'])==y['id']==rec['i']==i
        h,w=y['height'],y['width']
        assert rec['f']==p['file']=='images/'+y['file_name']
        assert len(rec['a'])==int(p['instances']) and len(rec['old'])==int(p['before'])
        for idx,a0 in enumerate(rec['old'],1):
            prior=cv2.imdecode(np.frombuffer(given.read(f'{i:03d}-{idx:02d}.png'),np.uint8),0)>0
            assert np.array_equal(prior,decode(h,w,a0['c']))
        union=np.zeros((h,w),bool)
        for k,frame in enumerate(rec['a'],1):
            x=masks[j];a1=coco['annotations'][j];j+=1
            assert a1['id']==int(x['annotation_id'])==j and i==int(x['image_id'])==a1['image_id']
            assert int(x['instance'])==k and x['file']==frame['f']
            raw=get(x['file'])
            assert sha(raw)==x['sha256']
            img=cv2.imdecode(np.frombuffer(raw,np.uint8),0)
            assert img.shape==(h,w) and np.all((img==0)|(img==255))
            mask=img==255
            assert int(mask.sum())==a1['area']==frame['area']==int(x['pixels'])>0
            assert not (mask&union).any()
            union|=mask
            assert a1['bbox']==list(cv2.boundingRect(img)) and a1['category_id']==1
            seg=a1['segmentation']
            assert seg['size']==[h,w] and seg['counts']==frame['c']
            assert np.array_equal(decode(h,w,seg['counts']),mask)
            if i>200 and k==1:assert np.array_equal(prior,mask)
    assert j==685
    print('PASS',len(z.namelist()),'files, 250 training photos, 553 source masks, 503 draft mappings, 685 reviewed PNG / COCO / viewer masks, 0 overlapping pixels, decoder',('pycocotools' if cm else 'independent NumPy'),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    receive='--receive' in sys.argv
    assert not receive or remote
    data=sys.stdin.buffer.read() if receive else safe(fn)
    digest=sha(data)
    if receive:assert digest==sys.argv[-1]
    else:assert digest==safe(Path(str(fn)+'.sha256')).decode().split()[0]
    check(data)
    if receive:
        for target,raw in ((fn,data),(Path(str(fn)+'.sha256'),(digest+'  '+fn.name+'\n').encode())):
            assert target.resolve()==target
            if not target.exists():
                with target.open('xb') as f:f.write(raw)
            assert safe(target)==raw
    print('verified',digest,fn,flush=True)
