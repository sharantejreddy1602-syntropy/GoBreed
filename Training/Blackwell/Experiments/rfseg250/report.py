"""Audit the local model release and build the offline validation report."""
from pathlib import Path
import sys,io,csv,json,base64,hashlib,zipfile
import numpy as np,cv2
E=Path(__file__).resolve().parent
R=E.parents[1]
assert R==Path('C:/GoBreed/Training/Blackwell')
sys.path.insert(0,str(E))
from metrics import metrics,assignments
TAG='rfseg250-s42-20261229'
O=R/'Results'/TAG
C=R/'Checkpoints'/TAG
P=R/'Results/maskreview250-20261229/GoBreed-Reviewed250'
def load(p):
    assert p.resolve()==p and p.is_relative_to(R) and '..' not in p.parts
    return p.read_bytes()
def save(p,s):
    assert p.resolve()==p and p.parent==O
    if isinstance(s,str):s=s.encode('utf8')
    if not p.exists():
        with p.open('xb') as f:f.write(s)
    assert load(p)==s
def js(p):return json.loads(load(p))
def table(p):return list(csv.DictReader(io.StringIO(load(p).decode('utf-8-sig'))))
def b64(raw):return base64.b64encode(raw).decode()
def digest(d):return hashlib.sha256(d).hexdigest()
def audit():
    cv2.setNumThreads(1)
    summary=js(O/'summary.json')
    cfg=js(O/'config.json')
    native=js(O/'native.json')
    assert summary['strict_reload'] and summary['best_epoch']==native['training_epoch']==6
    assert digest(load(C/'best.safetensors'))==native['checkpoint_sha']==summary['checkpoint']['sha256']
    assert load(C/'predict_cattle.py')==load(E/'predict_cattle.py')
    assert all(digest(load(E/f))==h for f,h in cfg['code_sha'].items())
    assert digest(load(O/'folds.csv'))==cfg['folds_sha']
    folds=table(O/'folds.csv')
    assert len(folds)==250 and all(x['original_split']=='train' for x in folds)
    train=[x for x in folds if x['fold']=='train']
    val=[x for x in folds if x['fold']=='validation']
    assert len(train)==200 and len(val)==50
    for field in ('sha256','animal_id','split_group','keep_together','component'):
        assert not {x[field] for x in train if x[field]}&{x[field] for x in val if x[field]}
    pairs=js(O/'native_pairs.json')
    track=[json.loads(s) for s in load(O/'history.jsonl').splitlines()]
    assert len(track)==12 and max(track,key=lambda t:t['mask_ap'])['epoch']==6 and track[-1]['stale']==6
    for s,stats in [(pairs,native),(js(O/'matches.json'),summary)]:
        for k,recs in s.items():
            assert [r['image_id'] for r in recs]==[int(x['image_id']) for x in val]
            a,_=metrics(recs)
            for item in a:assert np.allclose(a[item],stats[k][item],atol=1.e-8),item
    photos=table(P/'photos.csv')
    labels=table(P/'masks.csv')
    raw=load(O/'validation_masks.zip')
    assert digest(raw)==native['saved_mask_sha']
    z=zipfile.ZipFile(io.BytesIO(raw))
    assert z.testzip() is None
    records={(r['image_id'],r['model']):r['predictions'] for r in json.loads(z.read('predictions.json'))}
    frames=[]
    counts=[0,0,0]
    def code(mask,idx,score):
        # Integer run endpoints on the row-major original pixel grid.
        flat=mask.ravel()
        runs=np.flatnonzero(np.diff(np.r_[0,flat.astype('uint8'),0])).tolist()
        assert sum(e-s for s,e in zip(runs[::2],runs[1::2]))==int(mask.sum())
        return dict(r=runs,k=idx,s=round(score*100,1))
    for pos,x in enumerate(val):
        i=int(x['image_id'])
        p=photos[i-1]
        img=load(P/p['file'])
        assert digest(img)==x['sha256']==p['sha256']
        h,w=int(p['height']),int(p['width'])
        gt=[]
        for a in labels:
            if int(a['image_id'])!=i:continue
            buf=load(P/a['file'])
            assert digest(buf)==a['sha256']
            gt.append(cv2.imdecode(np.frombuffer(buf,np.uint8),0)>0)
        assert len(gt)==int(x['instances'])
        counts[0]+=len(gt)
        frame=dict(i=i,g=p['split_group'],b=p['source_breed'],h=h,w=w,im=b64(img),flags=int(p['cautions']),
                   sets=[[code(m,j,1.) for j,m in enumerate(gt)]],hit=[],extra=[])
        for level,model in enumerate(('pretrained','selected'),1):
            r=pairs[model][pos]
            hits,ids=assignments(r,.5)
            preds=records[i,model]
            assert len(preds)==sum(v>=.5 for v in r['scores'])
            counts[level]+=len(preds)
            group=[]
            for j,pr in enumerate(preds):
                buf=z.read(pr['file'])
                m=cv2.imdecode(np.frombuffer(buf,np.uint8),0)>0
                assert m.shape==(h,w) and int(m.sum())==pr['area'] and abs(pr['score']-r['scores'][j])<1e-6
                for k,truth in enumerate(gt):
                    iou=np.count_nonzero(m&truth)/np.count_nonzero(m|truth)
                    assert abs(r['iou'][j][k]-iou)<1.e-5,(i,j,k,iou,r['iou'][j][k])
                group.append(code(m,int(ids[j]),pr['score']))
            hit=int(hits[:len(preds)].sum())
            frame['hit'].append(hit)
            frame['extra'].append(len(preds)-hit)
            frame['sets'].append(group)
        frames.append(frame)
    assert counts==[137,115,125]
    stats=dict(training_photos=len(train),validation_photos=len(val),recorded_link_overlap=0,original_split='train',
               references=counts[0],pretrained_predictions=counts[1],tuned_predictions=counts[2],
               native_pairwise_ious_verified=True,mask_AP_reproduced=True,model_sha256=native['checkpoint_sha'],
               internal_only=True,independent_human_labels=False)
    save(O/'audit.json',json.dumps(stats,indent=2)+'\n')
    payload=json.dumps(dict(frames=frames,epoch=[r['mask_ap'] for r in track],pre=summary['pretrained']['mask_ap'],
                             best=summary['best_epoch']),ensure_ascii=True,separators=(',',':')).replace('<','\\u003c')
    html=load(E/'comparison.html').decode()
    assert html.count('__PAYLOAD__')==1
    save(O/'report.html',html.replace('__PAYLOAD__',payload))
    print('PASS',stats,'viewer size',len(payload))
if __name__=='__main__':audit()
