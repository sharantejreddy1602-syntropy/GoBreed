"""Independent local scoring of the fixed-head Blackwell inference results."""
import json,csv,io,sys,hashlib,math
from pathlib import Path as P
from collections import Counter,defaultdict
import numpy as np
study=P(__file__).resolve().parent
sys.path.insert(0,str(study))
from backgrounds import bw,root,split,folder,V,TR,M,m,js,once
assert __debug__ and bw==P('C:/GoBreed/Training/Blackwell')
a=js(folder/'finished.json')
plan=js(folder/'plan.json')
ref=bw/'Results'/a['reference']
truth=m.table(ref/'validation_predictions.csv')
cls=a['classes']
assert a['status']=='PASS' and a['test_images_used']==a['optimizer_steps']==0 and a['best_epoch']==16
assert a['classifier_sha256']==m.sha(bw/'Checkpoints'/a['reference']/'best_head.safetensors')
assert a['original_max_abs_error']==0 and a['scored_images']==605+47*599
assert a['probabilities_sha256']==m.sha(folder/'responses.npz')
for path,h in a['inputs'].items():
 p=split/'manifest.csv' if path=='Dataset/Working Split/manifest.csv' else bw/path
 assert m.sha(p)==h,path
for f,h in a['code'].items():assert m.sha(study/f)==h
for stage in ['masks','classifier']:
 hashes=js(bw/'Transfers'/folder.name/(stage+'.json'))
 for f,h in hashes.items():assert m.sha(folder/f)==h
for src in plan['external']:
 name=src['id']
 assert m.sha(folder/'external'/(name+'.png'))==src['prepared_sha256']
 assert m.sha(folder/'backdrops'/(name+'.jpg'))==src['sha256']
for z in plan['donors']:
 r=TR[z['key']]
 assert r['split']=='train' and r['breed']==z['breed'] and r['split_group']==z['group']
 assert m.sha(split/r['relative_path'])==z['key']
assert not {r['split_group'] for r in V}&{r['split_group'] for r in TR.values()}
with np.load(folder/'responses.npz',allow_pickle=False) as z:
 probs=z['p']
 views=z['view'].tolist()
 I=z['matched'].tolist()
 assert z['keys'].tolist()==[r['sha256'] for r in V]
assert views==a['views'] and len(set(views))==48 and probs.shape==(605,48,5)
assert I==[i for i,r in enumerate(V) if M[r['sha256']]['method']!='miss']
assert len(I)==599 and len(V)==len(truth)==605
assert np.isnan(probs[list(set(range(605))-set(I)),1:]).all()
assert np.isfinite(probs[I]).all() and (abs(probs[I].sum(-1)-1)<1e-5).all()
for i,(r,t) in enumerate(zip(V,truth,strict=True)):
 assert r['split']=='val' and all(r[k]==t[k] for k in ['relative_path','animal_id','split_group','breed'])
 assert m.sha(split/r['relative_path'])==r['sha256']
 assert np.array_equal(probs[i,0,:].astype('float64'),[float(t['prob_'+c]) for c in cls])
 assert cls[probs[i,0,:].argmax()]==t['prediction']
 if i in I:assert plan['patches'][r['sha256']]['i']==i
donors=np.array([cls.index(v['breed']) for v in plan['donors']])
assert Counter(donors.tolist())=={i:4 for i in range(5)}
Vall=np.array([cls.index(r['breed']) for r in V])
y=Vall[I]
n=len(I)
ix=np.arange(n)
S=[V[i] for i in I]
G=sorted(set(x['split_group'] for x in S))
gi=np.array([G.index(x['split_group']) for x in S])
q=probs[I]
pred=q.argmax(2)
assert np.all(np.isfinite(q)) and q.min()>=0 and q.max()<=1
ids={v:np.full((n,1),views.index(v)) for v in ('original','neutral','patch','erased')}
def subset(bg):
 return np.array([i for i,v in enumerate(views) if v.startswith(bg+'_')])
for prefix in ['patch','wide']:
 setid=subset(prefix)
 assert [views[t] for t in setid]==[prefix+'_'+d['id'] for d in plan['donors']]
 for same in [False,True]:
  k=('wide_' if prefix=='wide' else '')+('same' if same else 'cross')
  ids[k]=np.array([setid[(donors==label)==same] for label in y])
ids['external']=np.tile(subset('external'),(n,1))
assert ids['external'].shape==(599,4)
assert np.all(np.sort(np.concatenate(list(ids.values()),axis=1),axis=1)==np.arange(48))
PRED={k:pred[ix[:,None],u] for k,u in ids.items()}
orig=PRED['original']
def cm(y,p):
 return np.bincount((5*y[:,None]+p).ravel(),minlength=25).reshape(5,5)
def measures(C):
 tp=np.diagonal(C,axis1=-2,axis2=-1)
 s=C.sum(axis=-1);pr=C.sum(axis=-2)
 acc=tp.sum(axis=-1)/C.sum(axis=(-1,-2))
 rec=tp/np.maximum(s,1e-15)
 f=2*tp/np.maximum(s+pr,1e-15)
 return np.stack([acc,f.mean(-1),rec.mean(-1)],axis=-1)
def stats(y,p):
 C=cm(y,p)
 t=np.diagonal(C)
 support=C.sum(1);guess=C.sum(0)
 acc,f,bal=measures(C)
 return dict(decisions=int(C.sum()),correct=int(t.sum()),accuracy=float(acc),macro_f1=float(f),balanced_accuracy=float(bal),
    matrix=C.tolist(),by_breed={c:dict(support=int(support[i]),correct=int(t[i]),predictions=int(guess[i]),
     precision=float(t[i]/max(1,guess[i])),recall=float(t[i]/max(1,support[i])),f1=float(2*t[i]/max(1,support[i]+guess[i]))) for i,c in enumerate(cls)})
def write_csv(name,rows):
 f=io.StringIO(newline='')
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 once(folder/name,f.getvalue().encode())
def analyze():
 original=stats(Vall,probs[:,0,:].argmax(1)[:,None])
 old=js(ref/'verified.json')['best_validation']
 assert original['correct']==old['correct']==569 and abs(original['macro_f1']-old['macro_f1'])<1e-10
 assert len(set(gi))==len(G)
 gen=np.random.default_rng(42)
 # Each resampled split group keeps all its photos and every background applied to each.
 B=5000
 weights=np.zeros((B,len(G)))
 for i in range(5):
  locs=np.unique(gi[y==i])
  assert not np.isin(gi[y!=i],locs).any()
  weights[:,locs]=gen.multinomial(len(locs),np.full(len(locs),1/len(locs)),size=B)
 values={};sims={};breed_rows=[]
 for k,p in PRED.items():
  rec=stats(y,p)
  refok=orig==y[:,None]
  hit=p==y[:,None]
  rec.update(repeats=int(p.shape[1]),changed=int((p!=orig).sum()),flip_rate=float((p!=orig).mean()),any_flip_images=int((p!=orig).any(axis=1).sum()),
    all_correct_images=int(hit.all(axis=1).sum()),any_correct_images=int(hit.any(axis=1).sum()),losses=int((refok&~hit).sum()),gains=int((~refok&hit).sum()),
    mean_true_score=float(q[ix[:,None],ids[k],y[:,None]].mean()))
  assert rec['correct']==int(refok.sum())*p.shape[1]-rec['losses']+rec['gains']
  if k in ['cross','wide_cross']:
   target=donors[ids[k]-subset('wide' if k.startswith('wide') else 'patch')[0]]
   assert (target!=y[:,None]).all()
   follows=p==target
   rec.update(donor_predicted=int(follows.sum()),wrong_donor_fraction=float(follows.sum()/(~hit).sum()),donor_rate=float(follows.mean()),
    donor_if_no_effect=float((~hit).mean()/4),donor_correct_before=int((refok&follows).sum()),donor_fraction_of_losses=float((refok&follows).sum()/rec['losses']))
  values[k]=rec
  bundle=np.stack([cm(y[gi==j],p[gi==j]) for j in range(len(G))])
  assert np.array_equal(bundle.sum(axis=0),np.array(rec['matrix']))
  sims[k]=measures((weights@bundle.reshape(len(G),25)).reshape(B,5,5))
  for i,c in enumerate(cls):
   breed_rows.append(dict(condition=k,breed=c,photos=int((y==i).sum()),**rec['by_breed'][c],changed=int((p[y==i]!=orig[y==i]).sum())))
  print(k,rec['correct'],rec['decisions'],'acc %.3f F1 %.3f balanced %.3f changed %.2f'%(100*rec['accuracy'],100*rec['macro_f1'],100*rec['balanced_accuracy'],100*rec['flip_rate']),rec['losses'],rec['gains'],rec.get('donor_fraction_of_losses',''))
 def delta(l,r):
  return {m:dict(pp=100*(values[l][m]-values[r][m]),interval95_pp=np.quantile((sims[l][:,i]-sims[r][:,i])*100,[.025,.975]).tolist()) for i,m in enumerate(['accuracy','macro_f1','balanced_accuracy'])}
 changes={k+'_vs_original':delta(k,'original') for k in values if k!='original'}
 for l,r in [('cross','same'),('wide_cross','wide_same'),('external','neutral')]:changes[l+'_vs_'+r]=delta(l,r)
 scenes={}
 for j in subset('external'):
  outcome=pred[:,j,None]
  scenes[views[j]]=dict(**stats(y,outcome),changed=int((outcome!=orig).sum()))
 summary=dict(status='PASS',reference=ref.name,classes=cls,matched=599,groups=len(G),all_original=original,
    excluded=[r['relative_path'] for i,r in enumerate(V) if i not in I],matched_support=dict(Counter(r['breed'] for r in S)),
    results=values,changes=changes,external_scenes=scenes,bootstrap_groups=B,seed=42,scored_inputs=int(np.isfinite(probs[:,:,0]).sum()),
    test_count=0,weight_updates=0,exact_original_match=605,source_digest=m.sha(folder/'responses.npz'),plan_digest=m.sha(folder/'plan.json'))
 assert summary['scored_inputs']==a['scored_images']
 once(folder/'summary.json',json.dumps(summary,indent=2,allow_nan=False).encode())
 write_csv('by_breed.csv',breed_rows)
 rows=[];expanded=[]
 for i,r in enumerate(S):
  entry={key:r[key] for key in ['relative_path','breed','split_group','sha256','collection']}
  entry.update(method=M[r['sha256']]['method'],**{k:cls[int(PRED[k][i,0])] for k in ['original','neutral','patch','erased']})
  for k in ['cross','same','external','wide_cross','wide_same']:
   entry[k+'_correct']=int((PRED[k][i]==y[i]).sum())
   entry[k+'_changed']=int((PRED[k][i]!=orig[i]).sum())
  rows.append(entry)
  for k,t in ids.items():
   for j in t[i]:
    expanded.append(dict(relative_path=r['relative_path'],breed=r['breed'],split_group=r['split_group'],condition=k,
      scene=views[j],prediction=cls[pred[i,j]],correct=int(pred[i,j]==y[i]),changed=int(pred[i,j]!=orig[i,0]),
      **{'prob_'+c:float(q[i,j,h]) for h,c in enumerate(cls)}))
 assert len(expanded)==n*48
 write_csv('predictions.csv',expanded);write_csv('paired_photos.csv',rows)
 write_csv('groups.csv',[dict(group=g,breed=S[np.where(gi==j)[0][0]]['breed'],photos=int((gi==j).sum()),
   **{k:float((p[gi==j]==y[gi==j,None]).mean()) for k,p in PRED.items()}) for j,g in enumerate(G)])
 print('Verified',len(rows),len(expanded),len(G),'groups',summary['scored_inputs'],'scored')
 print('cross vs same',changes['cross_vs_same']['macro_f1'])
if __name__=='__main__':analyze()
