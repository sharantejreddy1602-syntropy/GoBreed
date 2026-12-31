"""Build a segmentation validation fold inside the classification training pool."""
import json,csv,hashlib,zipfile,io,itertools,random
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
E=Path(__file__).resolve().parent
R=E.parents[1]
Z=R/'Results/maskreview250-20261229/GoBreed-Reviewed250.zip'
assert hashlib.sha256(Z.read_bytes()).hexdigest()=='ba1f03fa316ae0c676d12a0ba29cedfbfb1335b828aeaade7e21aad3294f0fbe'
with zipfile.ZipFile(Z) as z:
    rows=list(csv.DictReader(io.StringIO(z.read('GoBreed-Reviewed250/photos.csv').decode())))
assert len(rows)==len({a['sha256'] for a in rows})==250 and {a['split'] for a in rows}=={'train'}
def build():
    # Transitive closure over non-empty animal IDs, split groups and sequence links.
    parent=list(range(250))
    def find(i):
        if parent[i]!=i:parent[i]=find(parent[i])
        return parent[i]
    for field in ('animal_id','split_group','keep_together'):
        idx={}
        for i,r in enumerate(rows):
            k=r[field].strip()
            if k:parent[find(i)]=find(idx.setdefault(k,i))
    buckets=defaultdict(list)
    for i,r in enumerate(rows):buckets[find(i)].append(r)
    groups=list(buckets.values())
    n=len(groups)
    breeds=sorted(set(r['source_breed'] for r in rows))
    def arr(f):return np.float64([sum(f(r) for r in g) for g in groups])
    test=[]
    for b in breeds:test.append((arr(lambda r:r['source_breed']==b),10,0))
    for f,weight in [(lambda r:int(r['instances']),1.0),(lambda r:int(r['cautions']),.6),
                     (lambda r:r['batch']=='pilot',1.1),(lambda r:int(r['instances'])==1,1.4),
                     (lambda r:int(r['instances'])>=4,1.4),(lambda r:int(r['instances'])==2,1.0)]:
        v=arr(f)
        test.append((v,round(.20*v.sum()),weight))
    for b in breeds:
        for f,weight in [(lambda r:int(r['instances']),.25),(lambda r:r['batch']=='pilot',.2)]:
            v=arr(lambda r:f(r) if r['source_breed']==b else 0)
            test.append((v,round(.20*v.sum()),weight))
    d=len(test)
    c=np.r_[np.random.default_rng(42).uniform(0,.0001,n),[a[2] for a in test]]
    constraints=[]
    for idx,(v,target,weight) in enumerate(test):
        e=np.eye(d)[idx]
        constraints.extend([LinearConstraint(np.r_[v,e],target,np.inf),LinearConstraint(np.r_[v,-e],-np.inf,target)])
    opt=milp(c,integrality=np.r_[np.ones(n),np.zeros(d)],constraints=constraints,
             bounds=Bounds(np.zeros(n+d),np.r_[np.ones(n),[0 if w==0 else np.inf for _,_,w in test]]))
    assert opt.success,opt.message
    result=[]
    for gi,g in enumerate(groups):
        split='validation' if opt.x[gi]>.5 else 'train'
        for r in g:
            result.append(dict(image_id=int(r['image_id']),fold=split,component=f'G{gi+1:03}',source_breed=r['source_breed'],
                     original_split=r['split'],split_group=r['split_group'],animal_id=r['animal_id'],
                     keep_together=r['keep_together'],sha256=r['sha256'],instances=int(r['instances']),
                     cautions=int(r['cautions']),batch=r['batch'],source_number=int(r['source_number'])))
    result.sort(key=lambda r:r['image_id'])
    for f in ['split_group','animal_id','keep_together','sha256','component']:
        assert not {a[f] for a in result if a['fold']=='validation' and a[f]}&{a[f] for a in result if a['fold']=='train' and a[f]}
    for fold in ('train','validation'):
        t=[a for a in result if a['fold']==fold]
        print(fold,len(t),sum(a['instances'] for a in t),'instances',sum(a['cautions'] for a in t),'cautions',
              len(set(a['component'] for a in t)),'components',Counter(a['source_breed'] for a in t),Counter(a['batch'] for a in t))
    buf=io.StringIO(newline='')
    out=csv.DictWriter(buf,fieldnames=list(result[0]))
    out.writeheader();out.writerows(result)
    path=E/'folds.csv'
    data=buf.getvalue().encode()
    assert path.resolve()==path
    if not path.exists():
        with path.open('xb') as f:f.write(data)
    assert path.read_bytes()==data
    print(hashlib.sha256(data).hexdigest())
if __name__=='__main__':build()
