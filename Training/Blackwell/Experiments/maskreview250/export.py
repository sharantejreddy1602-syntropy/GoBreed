"""Build reviewed training annotations on the original image grid from the audit archive."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review import *
from decisions import *
T=V/'GoBreed-Reviewed250'
assert sha(file(V/'verified.zip'))=='9a2de6388ae9509a273516883a7521343383492e8f1bc799a7ca409a05924e0d'
result=rawzip('verified.zip')
notes=json.loads(result.read('notes.json'))
choices=json.loads(result.read('proposals.json'))
metrics=json.loads(rawzip('prelim.zip').read('metrics.json'))
def rle(a):
    flat=a.reshape(-1,order='F')
    flips=np.flatnonzero(flat[1:]!=flat[:-1])+1
    counts=np.diff(np.r_[0,flips,len(flat)]).tolist()
    if flat[0]:counts.insert(0,0)
    return dict(size=list(a.shape),counts=counts)
def decode(seg):
    lens=seg['counts']
    return np.repeat(np.arange(len(lens))%2,lens).reshape(seg['size'],order='F').astype(bool)

def prepare():
    files={}
    def put(k,v):
        assert k not in files and (T/k).is_relative_to(T) and '..' not in Path(k).parts
        files[k]=v if isinstance(v,bytes) else v.encode('utf8')
    records=[]
    photos=[]
    masks=[]
    review=[]
    pilot=[]
    added=[]
    coco=dict(info=dict(description='GoBreed cattle instance masks, training pool, AI reviewed',version='2026-12-29'),
              images=[],annotations=[],categories=[dict(id=1,name='cattle',supercategory='animal')])
    groupkeys=set()
    totals=Counter()
    actions=Counter()
    assert len(notes)==685 and len(choices)==136
    for r in info:
        i=r['i']
        old=i>200
        number=i-200 if old else i
        breed=r['breed']
        group=r['split_group']
        f=f'images/{i:03d}.jpg'
        raw=file(D/r['relative_path'])
        assert sha(raw)==r['sha256'] and (D/r['relative_path']).is_relative_to(D/'train')
        h,w=r['h'],r['w']
        assert cv2.imdecode(np.frombuffer(raw,np.uint8),1).shape[:2]==(h,w)
        put(f,raw)
        links=[t for t in notes.values() if t['image_id']==i]
        original={a['name']:a for a in r['originals']}
        proposed={a['name']:a for a in r['proposals']}
        nadded=len(links)-len(original)
        caption=pilot_notes.get(number,'No additional animal resolved in this photo.') if old else focus.get(i,'')
        temp=dict(i=i,b=breed,g=group,f=f,w=w,h=h,flag=r['flagged'],note=caption,a=[],old=[])
        groupkeys.add(group)
        photos.append(dict(image_id=i,batch='pilot' if old else 'additional',source_number=number,file=f,
                    source_breed=breed,split='train',split_group=group,animal_id=r['animal_id'],
                    keep_together=r['keep_together'],source_path=r['relative_path'],sha256=r['sha256'],
                    width=w,height=h,before=len(original),added=nadded,instances=len(links),flagged_pilot=int(r['flagged']),
                    cautions=sum(bool(t['caution']) for t in links),notes=caption))
        coco['images'].append(dict(id=i,width=w,height=h,file_name=Path(f).name))
        if old:
            pilot.append(dict(pilot_index=number,image_id=i,originally_flagged=int(r['flagged']),file=f,
                    breed_folder=breed,group=group,primary_pixels_unchanged=1,additional_masks=nadded,
                    final_masks=len(links),observation=caption))
        occupied=np.zeros((h,w),np.bool_)
        totals['pilot' if old else 'new']+=len(links)
        totals['added_flagged' if r['flagged'] else 'added_other' if old else 'added_new']+=nadded
        for seq,t in enumerate(links,1):
            uid=t['key']
            kind='added' if uid not in original else 'pilot primary' if old else 'refined'
            added_now=kind=='added'
            item=original.get(uid,proposed.get(uid,{}))
            detector=item.get('model','targeted')
            n=len(masks)+1
            name=f'masks/{i:03d}-{seq:02d}.png'
            mask=result.read(uid+'.png')
            m=cv2.imdecode(np.frombuffer(mask,np.uint8),0)
            assert m.shape==(h,w) and np.all((m==0)|(m==255))
            fg=m==255
            area=int(fg.sum())
            assert area==t['pixels'] and area>0 and not np.any(occupied&fg)
            occupied|=fg
            seg=rle(fg)
            assert np.array_equal(decode(seg),fg)
            box=bbox(fg)
            assert box[2]>0 and box[3]>0
            put(name,mask)
            coco['annotations'].append(dict(id=n,image_id=i,category_id=1,iscrowd=0,bbox=box,area=area,segmentation=seg))
            a=dict(image_id=i,annotation_id=n,instance=seq,category='cattle',file=name,width=w,height=h,
                   pixels=area,sha256=sha(mask),action=kind,review_key=uid,origin=detector,
                   source_annotation=item.get('annotation') or '',caution=t['caution'],edits=t['edits'])
            masks.append(a)
            temp['a'].append(dict(f=name,c=seg['counts'],area=area,add=added_now,warn=t['caution']))
            if added_now:
                added.append(dict(batch=photos[-1]['batch'],source_number=number,photo=f,**a))
            else:
                prior=inputs.read(uid+'.png')
                assert sha(prior)==item['sha']
                before=mat(inputs,uid)
                prior_area=int(before.sum())
                assert prior_area==t['source_area']
                temp['old'].append(dict(f='',c=rle(before)['counts'],area=prior_area))
                if old:
                    assert seq==1 and np.array_equal(fg,before)
                else:
                    met=metrics[uid]
                    change=t['changed_pixels']
                    assert change==int(np.count_nonzero(fg^before))
                    action='redrawn' if uid=='198-03' else 'outline and instance edit' if any(x not in ['resolve overlap',''] for x in t['edits'].split(' | ')) else 'outline and overlap' if t['edits'] else 'outline'
                    actions[action]+=1
                    review.append(dict(draft_annotation=item['annotation'],image_id=i,group=group,
                        draft_file='masks/'+uid+'.png',draft_sha256=item['sha'],reviewed_annotation=n,reviewed_file=name,
                        reviewed_sha256=a['sha256'],model=detector,method=met['variant'],action=action,
                        draft_pixels=prior_area,reviewed_pixels=area,added_pixels=int((fg&~before).sum()),
                        removed_pixels=int((before&~fg).sum()),changed_pixels=change,
                        draft_to_review_iou=t['draft_iou'],sam_scale_agreement=met['cross_scale_iou'],
                        edits=t['edits'],caution=t['caution']))
        assert len(temp['old'])==len(original) and len(links)>=1 and (old or len(links)>=2)
        records.append(temp)
        if i%50==0:print('export checked',i,flush=True)
    assert [t['draft_annotation'] for t in review]==list(range(1,504))
    assert len({p['sha256'] for p in photos})==len(photos)==250
    assert len(masks)==len({a['sha256'] for a in masks})==685
    assert len([p for p in pilot if p['originally_flagged']])==19
    assert all(p['additional_masks'] for p in pilot if p['originally_flagged'])
    flagged=[q for q in pilot if q['originally_flagged']]
    cautions=[a for a in masks if a['caution']]
    stats=dict(training_photos=len(photos),unique_source_groups=len(groupkeys),training_only=True,
               validation_photos=0,test_photos=0,source_manifest_sha256=sha(file(D/'manifest.csv')),
               original_draft_masks=len(review),drafts_with_pixel_changes=sum(bool(t['changed_pixels']) for t in review),
               draft_actions=dict(actions),new_batch_masks=totals['new'],added_in_200=totals['added_new'],
               original_pilot_targets_unchanged=50,pilot_masks=totals['pilot'],added_in_flagged_19=totals['added_flagged'],
               flagged_with_additions=sum(q['additional_masks']>0 for q in flagged),added_in_other_31=totals['added_other'],
               other_pilot_numbers=[q['pilot_index'] for q in pilot if not q['originally_flagged'] and q['additional_masks']],
               count_after=len(masks),added_instances=len(added),candidate_dispositions=dict(Counter(x['decision'] for x in choices)),
               masks_with_cautions=len(cautions),drafts_with_cautions=sum(bool(t['caution']) for t in review),
               cautions_by_reason=dict(Counter(s for x in cautions for s in x['caution'].split(' | '))),
               photo_counts_by_source_folder=dict(Counter(p['source_breed'] for p in photos)),
               mask_counts_by_source_folder=dict(Counter(photos[a['image_id']-1]['source_breed'] for a in masks)),
               per_photo_histogram=dict(Counter(x['instances'] for x in photos)),pixel_overlaps=0,
               empty_masks=0,duplicate_mask_files=0,source_photo_sha256_matches=len(photos),
               exact_rle_round_trips=len(masks),method='AI-assisted visual and geometric review. No independent human reference.',
               source_checksums={f:sha(file(V/f)) for f in ['inputs.zip','sam.zip','follow.zip','follow2.zip','verified.zip']})
    for k,rows in [('photos',photos),('masks',masks),('review_503',review),('pilot_50',pilot),
                 ('flagged_19',flagged),('added_instances',added),('cautions',cautions),('proposal_decisions',choices)]:
        put(k+'.csv',tocsv(rows))
    put('annotations/instances.json',json.dumps(coco,separators=(',',':'))+'\n')
    put('audit.json',pretty(stats))
    html=file(E/'review.html').decode()
    assert html.count('__RECORDS__')==1
    html=html.replace('__TOTAL__',str(len(masks))).replace('__ADDED__',str(len(added)))
    put('index.html',html.replace('__RECORDS__',json.dumps(records,separators=(',',':')).replace('<','\\u003c')))
    put('README.md',file(E/'review-notes.md'))
    sums={k:sha(data) for k,data in files.items()}
    put('SHA256SUMS.txt',''.join(sums[k]+'  '+k+'\n' for k in sorted(sums)))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for k,data in sorted(files.items()):write(z,T.name+'/'+k,data)
    with zipfile.ZipFile(buf) as z:
        assert z.testzip() is None
        assert all(z.read(T.name+'/'+k)==data for k,data in files.items())
    for k,data in files.items():save(T/k,data)
    save(V/(T.name+'.zip'),buf.getvalue())
    digest=sha(buf.getvalue())
    save(V/(T.name+'.zip.sha256'),digest+'  '+T.name+'.zip\n')
    print('PASS',len(files),digest,len(buf.getvalue()),'bytes',stats['draft_actions'],len(cautions),
          len(groupkeys),'groups',flush=True)
if __name__=='__main__':
    assert not sys.flags.optimize
    prepare()
