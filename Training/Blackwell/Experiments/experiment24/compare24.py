"""Group-aware comparison. Evaluate only the archived validation predictions."""
import sys,json,math,statistics as stat
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit24 import HERE,ROOT,R,SEG,REF,E21,AUG,names,recipe,table,val,vm,save,predictions,js,c,sha
DISPLAY={'exp21':'21 / full photos','exp22':'22 / augmented','exp23c':'23.c / augmented + weighted','seg':'Tuned Approach B',
         'a':'24.a / masked','b':'24.b / mixed','a_full':'24.a on originals','b_mask':'24.b on masks'}
PRIMARY=['exp21','exp22','exp23c','seg','a','b']
SUMMARY=['exp23c','seg','a','b']
GROUPS=['Hallikar 3','Gir 3','Tharparkar 9']
def prepare(ra,rb):
    assert ra.startswith('experiment24a-s42-') and rb.startswith('experiment24b-s42-')
    pair=R/('experiment24-pair-'+rb.split('-')[-1])
    assert pair.parent==R and pair.resolve()==pair
    a,b=R/ra,R/rb
    audits=[js(f/'audit.json') for f in [a,b]]
    for folder,result in zip([a,b],audits,strict=True):
        assert result['status']=='PASS' and not result['test_images_used'] and result['run']==folder.name
    hista,histb=[js(f/'epochs.json') for f in [a,b]]
    for ha,hb in zip(hista,histb):
        assert ha['epoch']==hb['epoch'] and ha['lr']==hb['lr'] and ha['train']['order_sha256']==hb['train']['order_sha256']
    runs=dict(exp21=E21,exp22=AUG,exp23c=REF,seg=SEG,a=a,b=b,a_full=a,b_mask=b)
    collected={}
    aligned=[{k:r[k] for k in ('relative_path','breed','animal_id','split_group','keep_together','sha256')} for r in val]
    for row in aligned:
        meta=vm[row['sha256']]
        row.update(mask=meta['method'],candidates=int(meta['rf_count'])+int(meta['yolo_count']))
    for key,f in runs.items():
        v=js(f/'verified.json')
        is_alt=key in ('a_full','b_mask')
        mask=key in ('a','seg','b_mask')
        assert v['status']=='PASS' and v['test_images_used']==0
        assert v['initial_head_sha256']==js(REF/'verified.json')['initial_head_sha256']
        expected=v['alternate_validation' if is_alt else 'best_validation']
        directory=f/'alternate' if is_alt else f
        met,guesses=predictions(directory,'masked' if mask else 'original',expected)
        for r,guess in zip(aligned,guesses,strict=True):
            r[key]=guess
        assert met['classified']==(599 if mask else 605)
        collected[key]=met
    assert len(aligned)==len({r['sha256'] for r in aligned})==605
    groupdata=c.blocks(aligned,'split_group')
    assert len(groupdata)==69 and all(len({r['breed'] for r in block})==1 for block in groupdata.values())
    def n(rows,k):return sum(r['breed']==r[k] for r in rows)
    def summarize(rows):return dict(images=len(rows),**{k:n(rows,k) for k in runs})
    groups=[dict(split_group=g,breed=rows[0]['breed'],**summarize(rows)) for g,rows in groupdata.items()]
    bybreed=[]
    for label in names:
        subgroups=[g for g in groups if g['breed']==label]
        for key in runs:
            bybreed.append(dict(breed=label,run=key,**collected[key]['breeds'][label],
                    groups=len(subgroups),mean_group_recall=stat.mean(v[key]/v['images'] for v in subgroups)))
    subsets={'previous_21':[r for r in aligned if r['breed']=='Hallikar' and r['seg']=='Bargur'],
             'missing':[r for r in aligned if r['mask']=='miss'],
             'covered':[r for r in aligned if r['mask']!='miss'],
             'multiple':[r for r in aligned if r['candidates']>1],
             'remaining':[r for r in aligned if r['split_group'] not in GROUPS[:2]]}
    subsets.update({g:groupdata[g] for g in GROUPS})
    assert len(subsets['previous_21'])==21 and len(subsets['missing'])==6 and len(subsets['covered'])==599
    outcomes={}
    for orig,new in [('seg','a'),('exp23c','b'),('a','b'),('exp23c','a'),('a_full','b'),('a','b_mask')]:
        label=new+'_vs_'+orig
        change=lambda r:int(r[new]==r['breed'])-int(r[orig]==r['breed'])
        gain=sum(change(r)>0 for r in aligned);loss=sum(change(r)<0 for r in aligned)
        assert gain-loss==collected[new]['correct']-collected[orig]['correct']
        for r in aligned:r[label]=change(r)
        groups_changed=Counter('improved' if g[new]>g[orig] else 'declined' if g[new]<g[orig] else 'tied' for g in groups)
        paired=[dict(r,baseline=r[orig]) for r in aligned]
        outcomes[label]=dict(reference=orig,new=new,corrected=gain,lost=loss,net=gain-loss,
                     accuracy_pp=(collected[new]['accuracy']-collected[orig]['accuracy'])*100,
                     f1_pp=(collected[new]['macro_f1']-collected[orig]['macro_f1'])*100,
                     interval_pp=c.interval(paired,new),groups=dict(groups_changed))
    aggregate=dict(status='PASS',pair=pair.name,validation_images=605,validation_groups=69,
          visits={k:js(f/'verified.json')['best_epoch'] for k,f in runs.items()},
          training={k:{v:rec[v] for v in ('epochs','best_epoch','updates','stopping','view_totals','primary','secondary')}
                    for k,rec in zip(('a','b'),audits)},test_images_used=0,
          matching_training_order_epochs=min(len(hista),len(histb)),primary=PRIMARY,names=DISPLAY,breeds=names,
          ids={k:f.name for k,f in runs.items()},metrics=collected,
          correct_by_subset={k:summarize(rr) for k,rr in subsets.items()},
          matched_mask_available={k:c.scores(subsets['covered'],k) for k in runs},
          hallikar_cases={k:dict(Counter(r[k] for r in subsets['previous_21'])) for k in runs},
          paired=outcomes,uncertainty='5,000 paired draws of entire validation split groups within breed, seed 42',
          selected_by='primary validation macro F1, then lower loss, then earlier epoch')
    pair.mkdir(exist_ok=True)
    for file,data in [('comparison.json',aggregate),('paired_predictions.csv',aligned),('per_breed.csv',bybreed),
                      ('per_group.csv',groups),('hallikar_cases.csv',subsets['previous_21']),('missing_masks.csv',subsets['missing'])]:
        save(pair,file,data)
    for k,met in collected.items():
        print(k,met['correct'],round(met['macro_f1']*100,4),round(met['accuracy']*100,4),
              [x['correct'] for x in met['breeds'].values()])
    print({k:v for k,v in aggregate['correct_by_subset'].items() if k in ['Hallikar 3','Gir 3','previous_21','missing']})
    for k in ('a_vs_seg','b_vs_exp23c','b_vs_a'):print(k,outcomes[k])
    return pair
if __name__=='__main__':prepare(*sys.argv[1:])
