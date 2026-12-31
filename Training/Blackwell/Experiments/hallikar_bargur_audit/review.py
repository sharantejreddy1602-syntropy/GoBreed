"""Assemble a local report from the locked validation records and diagnostic replays."""
from pathlib import Path as P
import sys,io,hashlib,csv,base64,json,statistics as st
from collections import Counter,defaultdict
from PIL import Image
here=P(__file__).resolve().parent
bw=here.parents[1]
root=bw.parents[1]
assert root==P('C:/GoBreed')==P.cwd() and here==bw/'Experiments/hallikar_bargur_audit'
sys.path.insert(0,str(bw/'Experiments/approach_b_tuned'))
import mask_io as m
split=root/'Working Split'
out=bw/'Results/approach-b-tuned-s42-20261229T204039Z'
prior=bw/'Results'/m.ORIGINAL_B
base=bw/'Results'/m.REF
report=out/'Hallikar-review'
assert report.resolve()==report
def save(name,data):
    p=report/name
    assert p.resolve()==p and p.parent==report
    if type(data)==list:
        buf=io.StringIO(newline='')
        w=csv.DictWriter(buf,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
        data=buf.getvalue()
    if type(data)==dict:data=json.dumps(data,indent=2,ensure_ascii=True,allow_nan=False)+'\n'
    if type(data)==str:data=data.encode('utf-8')
    if not p.exists():
        with p.open('xb') as f:f.write(data)
    assert p.read_bytes()==data
def js(p):return json.loads(p.read_bytes())
def index(p):return {r['relative_path']:r for r in m.table(p)}
def key(r):return r['relative_path']
def fnum(r):return P(key(r)).stem.removeprefix('Hallik ')
def mid(rows,col):return st.median(float(info[key(r)][col]) for r in rows)
def encode(img,limit=390):
    im=img.copy()
    im.thumbnail((limit,limit),Image.Resampling.LANCZOS)
    buf=io.BytesIO()
    im.save(buf,'JPEG',quality=86)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
def pics(p,full):
    row=manifest[p]
    assert row['split']=='train' or (row['split']=='val' and p in focus)
    rgb=m.open_photo(split,row,{row['sha256']:int(masks[1][p]['clockwise'])})
    res=[encode(rgb)] if full else []
    for source,data in zip([prior,out],masks):
        if not full and source==prior:continue
        item=data[p]
        assert item['sha256']==row['sha256'] and item['file']==row['sha256']+'.png'
        path=source/'masks'/item['file']
        assert m.sha(path)==item['mask_sha256']
        with Image.open(path) as mask:
            cut=m.composite(rgb,mask)
            res.append(encode(cut,390 if full else 280))
        if full and source==out:
            w,h=cut.size
            longest=max(w,h)
            rw,rh=[(v*224+longest//2)//longest for v in [w,h]]
            patch=Image.new('RGB',(224,224),tuple(m.RULE['background_rgb']))
            patch.paste(cut.resize((rw,rh),Image.Resampling.BICUBIC),((224-rw)//2,(224-rh)//2))
            res.append(encode(patch))
    return res

refs=[index(folder/'validation_predictions.csv') for folder in (base,prior,out)]
masks=[index(f/'masks.csv') for f in [prior,out]]
assert m.sha(split/'manifest.csv')==js(out/'segmentation.json')['source_manifest_sha256']
manifest={key(r):r for r in m.table(split/'manifest.csv') if r['split'] in ('train','val') and r['breed'] in ('Hallikar','Bargur')}
info=index(report/'inputs.csv')
assert set(info)==set(manifest) and len(info)==895
assert all(manifest[p][k]==r[k] for p,r in info.items() for k in ('split','breed','sha256','split_group','animal_id'))
assert js(report/'checks.json')['probe_sha256']==m.sha(here/'probe.py')
checks=js(report/'matched_checks.json')
assert checks['code']==m.sha(here/'matched.py') and not checks['updated'] and checks['test_images_used']==0
assert all(not x['changed'] and x['max_probability_difference']==0 for x in checks['replay'].values())
val=m.table(out/'three_way_predictions.csv')
hal=[r for r in val if r['breed']=='Hallikar']
bad=[r for r in hal if r['tuned']=='Bargur']
focus={key(r) for r in bad}
h3=[r for r in hal if r['animal_id']=='Hallikar 3']
correct=[r for r in h3 if r['tuned']=='Hallikar']
other=[r for r in hal if r not in h3]
barg=[r for r in val if r['breed']=='Bargur']
usable=[r for r in hal if r['tuned']!='abstain']
assert [len(i) for i in [hal,h3,bad,correct,other,barg,usable]]==[82,62,21,36,20,71,78]
assert all(r['animal_id']==r['split_group']=='Hallikar 3' and r['keep_together']=='L14' and r['tuned_method']=='rf' for r in bad)
assert len({r['sha256'] for r in bad})==21
for r in bad:
    for ref,k in zip(refs,['baseline','original','tuned']):
        assert ref[key(r)]['prediction']==r[k] and ref[key(r)]['breed']=='Hallikar'
inputs=m.table(report/'matched.csv')
matrix={(key(r),r['head'],r['input']):r for r in inputs if r['layout']=='tuned'}
headers=['whole','old','tuned']
def pred(r,h,x):return matrix[key(r),h,x]['prediction']
def counts(rows,h,x):
    return dict(Counter(pred(r,h,x) for r in rows))
def top(p,size):
    r=max([q for q in patches[p] if int(q['size'])==size],key=lambda q:float(q['drop_B_minus_H']))
    return dict(x=int(r['x']),y=int(r['y']),size=size,drop=float(r['drop_B_minus_H']),result=r['occluded'])
patches=defaultdict(list)
for q in m.table(report/'patches.csv'):patches[key(q)].append(q)
assert set(patches)==focus and sum(map(len,patches.values()))==3701
nn=defaultdict(dict)
for q in m.table(report/'neighbors.csv'):
    if key(q) in focus and q['input']=='tuned' and q['within_breed']=='1':
        assert manifest[q['example']]['split']=='train' and manifest[q['example']]['breed']==q['breed']
        nn[key(q)][q['breed']]=q

notes={
'(186)':'Side view with a clearly marked white face. The outline follows the standing animal. The hindquarters reach the left photo edge.',
'(191)':'The head, flank and white markings are visible. The lower legs are slightly soft. The ropes remain near the head.',
'(193)':'The head approaches the right edge. Facial detail is soft in the original. Both masks retain the muzzle and trunk.',
'(195)':'Side view by the tap. The tether and muzzle overlap. The mask boundary there is less certain than the torso.',
'(199)':'Side view by the trough. The old mask and new mask gave different labels under both masked classifiers.',
'(201)':'The lower legs are blurred while the head and white belly marks remain visible. The head is close to the right edge.',
'(209)(1)':'A clear view of the white-marked face and dark torso. Experiment 21 also predicted Bargur on the full photo.',
'(214)':'Profile toward the tap. The rear is cropped in the original. Both the new mask and new classifier were needed for this switch.',
'(218)':'The original has visible motion blur around the face and legs. The animal is still identifiable in both masks.',
'(219)':'A broadside view with the animal looking toward the camera. The body and head survive both masks.',
'(234)':'Rear three-quarter view. Most of the head is already out of frame at the left edge. Visible body and leg detail dominate.',
'(235)':'The original is blurred across the face and body. The mask retains the standing animal but cannot restore fine detail.',
'(244)':'Rear three-quarter view with the head largely outside the original frame. Bargur and Hallikar scores are very close.',
'(245)':'The dark body and face blaze remain visible. The hindquarters extend to the original left edge.',
'(246)':'Rear view with a moving front leg. The original cuts off most of the head. Small changes to the edge affect the prediction.',
'(248)':'Rear view at the trough. The original clips the head. The white belly marking and dark torso remain visible.',
'(274)':'Head and upper torso close-up. The rear half and most legs are outside the original photo.',
'(278)':'The original cuts off the face. Both the full-image and masked classifiers predicted Bargur.',
'(287)':'A standing view with the flank and marked face visible. The full-image Hallikar and Bargur scores were close.',
'(297)':'A close-up of the face. A second animal appears in the distant background. The selected mask follows the foreground animal.',
'(298)':'View by the tap with the tether overlapping the muzzle. A similar pose appears in photo 195.'}
assert set(notes)==set(map(fnum,bad))

def why(r):
    if r['original']=='Hallikar':
        return {'(199)':'Mask change','(214)':'Both changes','(297)':'Classifier change'}[fnum(r)]
    if r['baseline']=='Bargur':return 'Already Bargur in Exp 21'
    return 'Already Bargur in original B'

def training(breed):
    rows=[r for r in info.values() if r['split']=='train' and r['breed']==breed]
    dark=[r for r in rows if float(r['luma'])<=mid(bad,'luma')]
    return dict(images=len(rows),median=mid(rows,'luma'),groups=len(set(r['split_group'] for r in rows)),
                dark=len(dark),dark_groups=len(set(r['split_group'] for r in dark)))
def diagnosis():
    data=[]
    records=[]
    samples={}
    for n,r in enumerate(bad,1):
        p=key(r)
        q=matrix[p,'tuned','tuned']
        assert all(float(q['prob_'+b])==float(refs[-1][p]['prob_'+b]) for b in ['Bargur','Hallikar','Ongole','Gir','Tharparkar'])
        assert abs(float(info[p]['mask_iou'])-float(r['mask_agreement']))<.000001
        ref=nn[p]
        for b in ['Hallikar','Bargur']:
            t=ref[b]['example']
            if t not in samples:samples[t]=pics(t,False)[0]
        decision={h:{x:dict(label=pred(r,h,x),b=float(matrix[p,h,x]['prob_Bargur']),h=float(matrix[p,h,x]['prob_Hallikar'])) for x in headers} for h in headers}
        for j,h in enumerate(headers):
            assert decision[h][h]['label']==refs[j][p]['prediction']
        row=dict(no=n,photo=P(p).name,relative_path=p,sha256=r['sha256'],animal_id=r['animal_id'],link=r['keep_together'],
                 exp21=r['baseline'],original_B=r['original'],tuned_B=r['tuned'],cause_test=why(r),
                 tuned_Bargur=float(q['prob_Bargur']),tuned_Hallikar=float(q['prob_Hallikar']),
                 mask_iou=float(r['mask_agreement']),mask_score=float(masks[-1][p]['score']),
                 candidates=int(r['tuned_candidates']),animal_brightness=float(info[p]['luma']),
                 old_head_new_mask=pred(r,'old','tuned'),new_head_old_mask=pred(r,'tuned','old'),
                 tuned_head_full=pred(r,'tuned','whole'),exp21_head_new_mask=pred(r,'whole','tuned'),
                 wider_edge=pred(r,'tuned','wider'),narrower_edge=pred(r,'tuned','narrower'),
                 neutral_grey=pred(r,'tuned','grey_backdrop'),brighter_subject=pred(r,'tuned','brighter_animal'),
                 nearest_Hallikar=ref['Hallikar']['example'],nearest_Bargur=ref['Bargur']['example'],review=notes[fnum(r)])
        records.append(row)
        data.append(dict(row=row,images=pics(p,True),matrix=decision,regions=[top(p,s) for s in (28,42)],ref=ref))
    assert [(r['photo'],r['old_head_new_mask'],r['new_head_old_mask']) for r in records if r['original_B']=='Hallikar']==[
        ('Hallik (199).jpg','Bargur','Hallikar'),('Hallik (214).jpg','Hallikar','Hallikar'),('Hallik (297).jpg','Hallikar','Bargur')]
    variants=['tuned','whole','old','context25','context50','context75','wider','narrower','grey_backdrop','brighter_animal','grey_animal','hidden_animal','silhouette']
    tests={x:{k:counts(rows,'tuned',x) for k,rows in [('cases',bad),('same_group_correct',correct),('hallikar_covered',usable),('bargur',barg)]
              if x!='old' or k!='hallikar_covered'} for x in variants}
    stats=dict(official_runs=checks['replay'],mask_iou=[min(r['mask_iou'] for r in records),st.median(r['mask_iou'] for r in records),max(r['mask_iou'] for r in records)],
               split_groups=1,linked_sequence='L14',validation=82,group_counts=dict(Counter(r['tuned'] for r in h3)),
               other_group_counts=dict(Counter(r['tuned'] for r in other)),crossed={h:{x:counts(bad,h,x) for x in headers} for h in headers},
               cases_by_history=dict(Counter(why(r) for r in bad)),tests=tests,
               training={b:training(b) for b in ['Hallikar','Bargur']},median_brightness=mid(bad,'luma'),
               same_group_correct_median=mid(correct,'luma'),patches=checks['patches'],
               changed_on_either_edge=sum(r['wider_edge']!='Bargur' or r['narrower_edge']!='Bargur' for r in records),
               nearest_Hallikar_wins=sum(float(nn[p]['Hallikar']['similarity'])>float(nn[p]['Bargur']['similarity']) for p in focus),
               test_images_used=0,weights_updated=False,source_rows_modified=0)
    assert stats['changed_on_either_edge']==8 and stats['median_brightness']==74 and stats['same_group_correct_median']==79
    assert stats['nearest_Hallikar_wins']==15 and stats['training']['Hallikar']['dark']==16 and stats['training']['Bargur']['dark']==79
    save('cases.csv',records)
    save('summary.json',stats)
    content=dict(data=data,samples=samples,summary=stats)
    template=(here/'view.html').read_text('utf8')
    assert template.count('__DATA__')==1
    save('report.html',template.replace('__DATA__',json.dumps(content,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')))
    save('findings.md',(here/'notes.md').read_bytes())
    print('Verified',len(records),'case rows,',len(samples),'training references.',stats['mask_iou'],stats['training'])
if __name__=='__main__':diagnosis()
