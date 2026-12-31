"""Recount decisions from exported labels, including paired flips and robustness controls."""
import sys,math,json,csv,statistics as st,io,hashlib
from pathlib import Path as P
from collections import Counter,defaultdict
study=P(__file__).resolve().parent
sys.path.insert(0,str(study))
from backgrounds import V,TR,M,folder,split,bw,js,once,m,frame,out,exc,Image,ImageOps
def run():
 summary=js(folder/'summary.json')
 cfg=js(folder/'plan.json')
 classes=summary['classes']
 exp=summary['results']
 idx={s['relative_path']:s for s in V}
 scene={a['id']:a['breed'] for a in cfg['donors']}
 counts=defaultdict(Counter)
 per=defaultdict(dict)
 raw={s['relative_path']:s['prediction'] for s in m.table(bw/'Results'/cfg['run']/'validation_predictions.csv')}
 prev=Counter()
 follows=Counter()
 labels=defaultdict(Counter)
 hits=defaultdict(list)
 holder=defaultdict(list)
 for r in m.table(folder/'predictions.csv'):
    p,t,k,v,l=[r[key] for key in ['relative_path','breed','condition','scene','prediction']]
    assert idx[p]['split']=='val' and t==idx[p]['breed'] and v not in per[p]
    pr=[float(r['prob_'+c]) for c in classes]
    assert classes[pr.index(max(pr))]==l and min(pr)>=0 and max(pr)<=1 and abs(sum(pr)-1)<1e-5
    per[p][v]=l
    assert (l==t)==bool(int(r['correct'])) and (l!=raw[p])==bool(int(r['changed']))
    if k=='original':assert l==raw[p]
    if v.startswith('patch_') or v.startswith('wide_'):
        area,name=v.split('_')
        same=scene[name]==t
        assert k==('wide_' if area=='wide' else '')+('same' if same else 'cross')
        if not same:
            follows[k]+=int(l==scene[name])
            labels[scene[name],k][l]+=1
        if area=='patch':holder[t,scene[name]].append(int(t==l))
    counts[k][t,l]+=1
    prev[k]+=int(l!=raw[p])
    hits[k,p].append(int(l==t))
 assert len(per)==599 and all(len(z)==48 for z in per.values())
 assert sum(raw[p]==idx[p]['breed'] for p in idx if p not in per)==6
 for k,c in counts.items():
    correct=sum(c[t,t] for t in classes)
    f1=[];rec=[]
    for t in classes:
        n=sum(c[t,u] for u in classes)
        pr=sum(c[u,t] for u in classes)
        f1.append(2*c[t,t]/(n+pr));rec.append(c[t,t]/n)
    stats=exp[k]
    assert math.isclose(st.mean(f1),stats['macro_f1']) and math.isclose(st.mean(rec),stats['balanced_accuracy'])
    assert sum(c.values())==stats['decisions'] and correct==stats['correct'] and prev[k]==stats['changed']
    assert math.isclose(correct/sum(c.values()),stats['accuracy'])
    if k in follows:assert follows[k]==stats['donor_predicted']
    assert all(len(hits[k,p])==stats['repeats'] for p in per)
 groups=m.table(folder/'groups.csv')
 assert len(groups)==69
 def sensitivity(k,b):
    changes={g['group']:100*(float(g[k])-float(g[b])) for g in groups}
    drop_one=[]
    for g in changes:
        keep=[p for p in per if idx[p]['split_group']!=g]
        drop_one.append(st.mean([st.mean(hits[k,p])-st.mean(hits[b,p]) for p in keep])*100)
    return dict(worse=sum(x<0 for x in changes.values()),same=sum(x==0 for x in changes.values()),better=sum(x>0 for x in changes.values()),
       mean_group_change_pp=st.mean(changes.values()),leave_one_group_out_delta_pp=[min(drop_one),max(drop_one)])
 q={k+'_vs_'+b:sensitivity(k,b) for k,b in [('cross','same'),('wide_cross','wide_same'),('external','original')]}
 conditionals={t:{b:st.mean(holder[t,b]) for b in classes} for t in classes}
 for row in cfg['patches'].values():
    key=row['key']
    with Image.open(exc/(key+'.png')) as im:
        assert not im.crop(row['box']).getbbox()
 q.update(status='PASS',all_labels_rechecked=48*599,conditional_accuracy=conditionals,background_regions_without_detected_cattle=599,
    conditions_checked=sorted(counts),label_digest=m.sha(folder/'predictions.csv'),study_id=folder.name,
    no_test_images=True,matched=len(per),validation=605)
 print({k:v for k,v in q.items() if 'vs' in k})
 for k,v in conditionals.items():print(k,[round(x*100,1) for x in v.values()])
 once(folder/'verification.json',json.dumps(q,indent=2).encode())
if __name__=='__main__':run()
