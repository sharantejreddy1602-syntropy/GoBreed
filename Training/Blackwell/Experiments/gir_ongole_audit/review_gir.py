"""Check the read-only replay against archived scores. All products belong to this separate review."""
from pathlib import Path as P
import sys,json,hashlib,csv,io,statistics as st,re,html,math
from collections import Counter
from urllib.parse import quote
scripts=P(__file__).resolve().parent
bw=scripts.parents[1]
root=bw.parents[1]
assert root==P('C:/GoBreed') and scripts==bw/'Experiments/gir_ongole_audit' and __debug__
split=root/'Working Split'
manifest=split/'manifest.csv'
first=bw/'Results/experiment24a-s42-20261230T072518Z'
current=bw/'Results/experiment25-s42-20261230T101840Z'
out=bw/'Results/approach-b-tuned-s42-20261229T204039Z'
work=bw/'Experiments/experiment25'
def sha(p):
 assert p.resolve()==p and p.is_relative_to(root)
 return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_bytes())
def table(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,data):
 assert p.parent==review and p.resolve()==p
 if isinstance(data,list):
  f=io.StringIO(newline='')
  w=csv.DictWriter(f,fieldnames=data[0])
  w.writeheader()
  w.writerows(data)
  data=f.getvalue()
 if isinstance(data,dict):data=json.dumps(data,indent=2,ensure_ascii=True,allow_nan=False)
 if not p.exists():
  with p.open('xb') as f:f.write(data.encode())
 assert p.read_bytes()==data.encode(),p
review=bw/'Results'/'experiment25-gir-review-20261230T101840Z'
def keys25(path):
 a=table(path)
 assert len(a)==len({r['relative_path'] for r in a})
 return {r['relative_path']:r for r in a if r['relative_path'].startswith('val/')}
paired=keys25(current/'paired_predictions.csv')
geometry=keys25(current/'crop_index.csv')
masks=keys25(out/'masks.csv')
val25=keys25(manifest)
a24=keys25(first/'validation_predictions.csv')
a25=keys25(current/'validation_predictions.csv')
unc=keys25(current/'uncropped'/'validation_predictions.csv')
orig=keys25(current/'alternate'/'validation_predictions.csv')
orig24=keys25(first/'alternate'/'validation_predictions.csv')
gg=[k for k,p in paired.items() if p['breed']=='Gir' and p['masked']=='Gir' and p['crop']=='Ongole']
assert len(gg)==17 and set(val25)==set(paired)==set(a24)==set(a25)==set(unc)==set(orig)==set(orig24)
def number(p):return int(re.search(r'\((\d+)\)',P(p).stem)[1])
bull=sorted([p for p in paired if paired[p]['split_group']=='Gir 3'],key=number)
assert len(bull)==69
data=js(review/'replay.json')
rows=data['rows']
def score(k,t):return rows[k]['outputs'][t]
def guess(k,t):
 p=score(k,t)['p']
 return data['classes'][p.index(max(p))]
def tags(k):return [guess(k,t) for t in ['24a_full','24a_crop','25_full','25_center','25_shift','25_crop']]
def origination(k):
 first=guess(k,'24a_crop')=='Ongole'
 second=guess(k,'25_full')=='Ongole'
 return ('both-alone' if second else 'crop-alone') if first else ('classifier-alone' if second else 'joint-only')
feeder=set([*range(56,65),*range(85,89),248,285,443,449,451,*range(3070,3080)])
turned={27,28,29,31,33,43,44,45,46,47,3054,3055}
def pose(k):
 if k not in bull:return 'Multiple animals'
 return 'At the trough' if number(k) in feeder else ('Facing away' if number(k) in turned else 'Front or profile')
sys.path.insert(0,str(work))
from preview25 import image,cg,m
def getframes(k):
 assert val25[k]['split']=='val'
 meta=masks[k]
 rgb=m.open_photo(split,val25[k],{meta['sha256']:int(meta['clockwise'])})
 mask=cg.read_mask(out/'masks',meta)
 g,crop=cg.verify(rgb,mask,meta)
 assert all(str(x)==geometry[k][c] for c,x in g.items())
 return [image(rgb,False),image(m.composite(rgb,mask)),image(crop)]

notes={
 248:'The muzzle is down inside the feed trough. This was a close call before cropping. The new classifier also says Ongole on the uncropped mask.',
 29:'Rear oblique view under mottled shade. The face is turned away. Moving the bull to the center at its original scale still gives Gir.',
 3055:'The head points toward the fence. The ear and side of the head are partly visible. Both classifiers switch when the animal fills more of the input.',
 3066:'An important exception. The bull faces the camera and the mask includes the horns, ears and muzzle. Both classifiers still switch on the larger crop.',
 3070:'Rear view with the muzzle in the trough. Neither changing the head alone nor applying the crop alone changes the winning breed here.',
 3079:'The large side view has the muzzle down at the feeder. The crop makes the bull slightly smaller. The new classifier already predicts Ongole before cropping.',
 31:'The bull is turned away and the hump hides most of its face. Both position-only checks also flip the new classifier. Position matters in this frame.',
 44:'The face is almost completely hidden. Gir and Ongole already scored closely under 24.a. Either the new classifier or the new crop alone flips this case.',
 56:'Rear three-quarter view. The trough hides much of the muzzle. Centering alone keeps the Gir prediction in both checks.',
 58:'This close side view already reaches the top of the source photo. The trough obscures the face. The new classifier predicts Ongole even without the crop.',
 60:'The bull is feeding. This is a small size change. The two centering checks disagree, so the precise position and resampling may matter.',
 61:'The head dips into the trough. The bull is retained and the person is excluded in both masked views. Only the combination of the new crop and new classifier flips the decision.',
 63:'The original already cuts off part of the rear. The crop keeps the mask and makes it slightly smaller. Enlargement cannot explain every error.',
 87:'Oblique rear view. The feet are cut off by the source frame and the head is low. The two highest scores on the crop are very close.',
 3165:'Two animals. The mask follows the adult behind the calf. The calf overlaps the adult and leaves a gap in its outline. The crop magnifies that incomplete view.',
 3166:'A second frame of the same scene. The foreground calf covers much of the adult. The mask keeps the adult with a cutout where the calf overlaps it.',
 3201:'Several animals overlap at the feeder. The selected mask is dominated by pale hindquarters and legs and lacks a clear face. The intended individual cannot be confirmed from the image label.'
}
groups={'crop-alone':'Crop sufficient, classifier alone insufficient',
        'classifier-alone':'Classifier sufficient, crop alone insufficient',
        'both-alone':'Either change sufficient','joint-only':'Both changes required'}
def rank2(k,t):
 p=score(k,t)['p']
 return data['classes'][sorted(range(5),key=lambda i:-p[i])[1]]
def test():
 assert set(notes)==set(map(number,gg)) and set(rows)==set(geometry)
 assert data['heads']=={'24a':first.name,'25':current.name} and data['status']=='PASS'
 assert data['head_updates']==data['test_images_used']==0 and data['classes']==['Bargur','Gir','Hallikar','Ongole','Tharparkar']
 for f,h in data['identity_checks'].items():
  p=manifest if f=='Dataset/Working Split/manifest.csv' else bw/f
  assert sha(p)==h,p
 assert len(rows)==599 and len(val25)==605 and len(set(val25)-set(rows))==6
 for k in set(val25)-set(rows):assert masks[k]['method']=='miss' and a24[k]['prediction']==a25[k]['prediction']=='abstain'
 for k,r in rows.items():
  assert r['sha256']==val25[k]['sha256']==geometry[k]['sha256']==masks[k]['sha256']==paired[k]['sha256']
  assert r['breed']==val25[k]['breed'] and val25[k]['split']=='val' and masks[k]['mask_sha256']==geometry[k]['mask_sha256']
  for t,s in r['outputs'].items():
   p=s['p']
   assert len(p)==5 and max(p)<=1 and min(p)>=0 and abs(sum(p)-1)<1e-5 and math.isfinite(s['gap'])
   assert abs(s['gap']-math.log(p[1]/p[3]))<.0001
  for t,archive in [('24a_full',a24),('25_full',unc),('25_crop',a25)]:
   assert archive[k]['sha256']==r['sha256'] and guess(k,t)==archive[k]['prediction']
   assert all(float(archive[k]['prob_'+n])==q for n,q in zip(data['classes'],score(k,t)['p']))
 assert set(gg)=={k for k,v in rows.items() if v['breed']=='Gir' and guess(k,'24a_full')=='Gir' and guess(k,'25_crop')=='Ongole'}
 assert all(rank2(k,'24a_full')=='Ongole' and rank2(k,'25_crop')=='Gir' for k in gg)
 assert all(masks[k]['method']=='rf' and masks[k]['clockwise']=='0' for k in gg)
 assert all(set(tags(k))=={'Gir','Ongole'} for k in gg)
 assert feeder|turned <= set(map(number,bull)) and not (feeder&turned)
 assert all(sha(split/k)==val25[k]['sha256'] for k in bull)
def describe(k):
 g=geometry[k]
 rec=dict(name=P(k).name,relative_path=k,split_group=paired[k]['split_group'],sha256=val25[k]['sha256'],
          visual_view=pose(k),notes=notes[number(k)],finding=groups[origination(k)],
          mask_method=masks[k]['method'],candidates=paired[k]['candidates'],scale_vs_full=float(g['scale_vs_full']),
          source_width=g['photo_width'],source_height=g['photo_height'],crop_width=g['width'],crop_height=g['height'],
          mask_pixels=int(g['pixels']),mask_sha256=masks[k]['mask_sha256'],mask_pixels_preserved=True)
 for t in ['24a_full','24a_crop','25_full','25_center','25_shift','25_crop']:
  rec[t]=guess(k,t)
  rec[t+'_Gir']=score(k,t)['p'][1]
  rec[t+'_Ongole']=score(k,t)['p'][3]
  rec[t+'_gap']=score(k,t)['gap']
 return rec
def counts(seq):
 scores={t:dict(Counter(guess(k,t) for k in seq)) for t in ['24a_full','24a_crop','25_full','25_center','25_shift','25_crop']}
 return dict(count=len(seq),changed_to_Ongole=sum(k in gg for k in seq),predictions=scores)
def audit():
 test()
 gir=[k for k,r in rows.items() if r['breed']=='Gir']
 assert len(gir)==279
 stable=[k for k in gg if all(guess(k,v)=='Gir' for v in ['25_full','25_center','25_shift'])]
 assert len(stable)==11
 matrix={k:[number(p) for p in gg if origination(p)==k] for k in groups}
 assert [len(i) for i in matrix.values()]==[6,3,1,7]
 other=[k for k in gir if k not in gg and guess(k,'24a_full')=='Gir']
 pose_summary={label:counts([k for k in bull if pose(k)==label]) for label in ['At the trough','Facing away','Front or profile']}
 result=dict(status='PASS',replay_sha256=sha(review/'replay.json'),probe_sha256=sha(scripts/'girprobe.py'),
  verifier_sha256=sha(P(__file__).resolve()),heads=data['heads'],validation_records=605,masked_validation=599,
  test_images_used=0,updates=0,replay_match=data['reference_checks'],reviewed=counts(gg),both_centering_checks_still_Gir=list(map(number,stable)),
  group_counts=dict(Counter(paired[k]['split_group'] for k in gg)),all_masked_gir=counts(gir),gir3=counts(bull),gir3_views=pose_summary,
  other_gir_correct_in_24a=len(other),other_runner_up_counts=dict(Counter(rank2(k,'24a_full') for k in other)),
  case_categories=matrix,category_key=groups,case_24a_runner_up=dict(Counter(rank2(k,'24a_full') for k in gg)),
  median_probability={t:{n:st.median(score(k,t)['p'][i] for k in gg) for i,n in [(1,'Gir'),(3,'Ongole')]} for t in ['24a_full','25_crop']})
 save(review/'summary.json',result)
 save(review/'cases.csv',[describe(k) for k in sorted(gg,key=lambda k:(int(paired[k]['split_group'].split()[-1]),number(k)))])
 save(review/'gir3_views.csv',[dict(name=P(k).name,relative_path=k,view=pose(k),changed_to_Ongole=int(k in gg),
  **{t:guess(k,t) for t in ['24a_full','24a_crop','25_full','25_center','25_shift','25_crop']}) for k in bull])
 print('Independent checks passed',len(rows),'masks',len(gir),'masked Gir',len(gg),'new errors',matrix)
 print([(h,g['count'],g['changed_to_Ongole']) for h,g in pose_summary.items()])
 return result
if __name__=='__main__':audit()
