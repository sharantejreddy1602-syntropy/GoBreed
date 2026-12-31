"""Compare matched validation images and the effect of cropping on selected groups."""
import sys,statistics as st
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit25 import A,B,FULL,SEG,ROOT,HERE,R,js,sha,table,names,c,predictions,val,vm,save
LABEL={'raw':'23.c / full photos','mixed':'24.b / mixed training','seg':'Tuned Approach B',
       'masked':'24.a / masked','crop':'25 / masked crop','uncropped':'25 head on 24.a inputs','original':'25 head on originals'}
MAIN=['raw','mixed','seg','masked','crop']
def compare(run):
    f=R/run
    audit=js(f/'audit.json')
    assert audit['status']=='PASS' and audit['run']==run and audit['hyperparameters_match_24a']
    cropdata={r['sha256']:r for r in table(f/'crop_index.csv')}
    photos=[]
    for r in val:
        p={k:r[k] for k in ('breed','split_group','animal_id','sha256','relative_path','keep_together')}
        mask=vm[p['sha256']]
        g=cropdata.get(p['sha256'])
        p.update(method=mask['method'],candidates=int(mask['rf_count'])+int(mask['yolo_count']),
                 padded=int(g['needs_padding']) if g else '',scale=float(g['scale_vs_full']) if g else '')
        photos.append(p)
    scores={}
    for key,folder,view in [('raw',FULL,'original'),('mixed',B,'original'),('seg',SEG,'masked'),('masked',A,'masked'),
                             ('crop',f,'masked'),('uncropped',f,'masked'),('original',f,'original')]:
        verification=js(folder/'verified.json')
        assert verification['status']=='PASS' and verification['test_images_used']==0
        assert verification['initial_head_sha256']==js(A/'verified.json')['initial_head_sha256']
        if key=='uncropped':directory,scorekey=folder/'uncropped','uncropped_validation'
        elif key=='original':directory,scorekey=folder/'alternate','alternate_validation'
        else:directory,scorekey=folder,'best_validation'
        met,labels=predictions(directory,view,verification[scorekey])
        scores[key]=met
        for p,pred in zip(photos,labels,strict=True):
            p[key]=pred
    for p in photos:
        p['change']=int(p['crop']==p['breed'])-int(p['masked']==p['breed'])
    def summary(rows):
        return dict(images=len(rows),**{k:sum(r[k]==r['breed'] for r in rows) for k in LABEL},
                    gained=sum(r['change']==1 for r in rows),lost=sum(r['change']==-1 for r in rows))
    groups=c.blocks(photos,'split_group')
    assert len(groups)==69
    subsets={'Hallikar 3':groups['Hallikar 3'],'Gir 3':groups['Gir 3'],'Tharparkar 9':groups['Tharparkar 9'],
             'prior_hallikar':[r for r in photos if r['breed']=='Hallikar' and r['seg']=='Bargur'],
             'covered':[r for r in photos if r['method']!='miss'],
             'multiple':[r for r in photos if r['candidates']>1],
             'padded':[r for r in photos if r['padded']==1],
             'larger':[r for r in photos if r['scale']!='' and r['scale']>1],
             'same_or_smaller':[r for r in photos if r['scale']!='' and r['scale']<=1]}
    assert len(subsets['prior_hallikar'])==21 and len(subsets['covered'])==599
    paired={}
    for k in ['masked','raw','mixed','uncropped']:
        rows=[dict(p,baseline=p[k]) for p in photos]
        paired[k]=dict(delta_accuracy_pp=100*(scores['crop']['accuracy']-scores[k]['accuracy']),
              delta_macro_f1_pp=100*(scores['crop']['macro_f1']-scores[k]['macro_f1']),
              paired_interval_pp=c.interval(rows,'crop'))
    brecords=[]
    for breed in names:
        for key in LABEL:
            brecords.append(dict(breed=breed,model=key,**scores[key]['breeds'][breed]))
    group_rows=[dict(group=g,breed=rows[0]['breed'],**summary(rows)) for g,rows in groups.items()]
    subset_rows={k:summary(v) for k,v in subsets.items()}
    result=dict(status='PASS',run=run,primary=MAIN,labels=LABEL,metrics=scores,paired=paired,all_photos=summary(photos),
                subsets=subset_rows,group_count=len(groups),test_images_used=0,matched_coverage={k:c.scores(subsets['covered'],k) for k in MAIN},
                bootstrap='5000 paired resamples of whole validation groups within each breed at seed 42',
                group_changes=dict(Counter('gained' if r['crop']>r['masked'] else 'lost' if r['crop']<r['masked'] else 'tied' for r in group_rows)))
    assert result['all_photos']['gained']-result['all_photos']['lost']==scores['crop']['correct']-scores['masked']['correct']
    for name,records in [('comparison.json',result),('paired_predictions.csv',photos),('breed_scores.csv',brecords),('group_results.csv',group_rows)]:
        save(f,name,records)
    summary_doc(f,result,audit)
    print(result['all_photos'],paired['masked'],result['group_changes'])
    for k,v in scores.items():print(k,v['correct'],v['accuracy'],v['macro_f1'],[z['correct'] for z in v['breeds'].values()])
    for k in ['Hallikar 3','Gir 3','prior_hallikar','larger','same_or_smaller']:print(k,subset_rows[k])

def summary_doc(f,d,audit):
    def line(*v):return '| '+' | '.join(map(str,v))+' |'
    z=d['all_photos'];v=d['metrics'];p=d['paired']['masked']
    lo,hi=p['paired_interval_pp']['macro_f1']
    lines=['# GoBreed | Experiment 25 with a 10% margin','',
           '[Training crop examples](../../Experiments/experiment25/crop_examples.html) · [Predictions](paired_predictions.csv) · [Training history](history.csv) · [Independent audit](audit.json) · [Best classifier](../../Checkpoints/'+d['run']+'/best.pt)','',
           f"The cropped classifier got {z['crop']} of 605 validation photos right. Against 24.a it corrected {z['gained']} errors while losing {z['lost']} earlier correct predictions. Macro F1 changed by {p['delta_macro_f1_pp']:+.2f} percentage points and accuracy by {p['delta_accuracy_pp']:+.2f} points.",
           '',f"The paired 95% interval for the macro F1 change was {lo:+.2f} to {hi:+.2f} points. It uses 5,000 resamples of whole validation groups within breed. It describes one split and one seed and excludes variation from training and model selection.",
           '',line('Run','Correct','Accuracy','Macro F1','Missing masks'),'|---|---:|---:|---:|---:|']
    for k in MAIN:
        a=v[k]
        lines.append(line(LABEL[k],a['correct'],f"{a['accuracy']:.2%}",f"{a['macro_f1']:.2%}",605-a['classified']))
    lines+=['','## Breed results','',line('Breed','Photos','24.a correct','25 correct','24.a F1','25 F1','25 precision','25 recall'),'|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in names:
        x,y=[v[k]['breeds'][name] for k in ('masked','crop')]
        lines.append(line(name,x['support'],x['correct'],y['correct'],f"{x['f1']:.2%}",f"{y['f1']:.2%}",f"{y['precision']:.2%}",f"{y['recall']:.2%}"))
    lines+=['','## Groups and scale','',line('Subset','Photos','24.a correct','25 correct','Gained','Lost'),'|---|---:|---:|---:|---:|---:|']
    for key,title in [('Hallikar 3','Hallikar 3'),('prior_hallikar','Prior 21 Hallikar errors'),('Gir 3','Gir 3'),('Tharparkar 9','Tharparkar 9'),('larger','Larger display scale'),('same_or_smaller','Same or smaller scale'),('padded','Margins beyond photo'),('multiple','Multiple mask candidates')]:
        row=d['subsets'][key]
        lines.append(line(title,*[row[n] for n in ('images','masked','crop','gained','lost')]))
    lines+=['','These subsets overlap. The 21 cases are the earlier fine-tuned Approach B Hallikar-to-Bargur mistakes. Scale compares the fit of the masked crop to that of the original frame.',
            '','## Training and verification','',
            f"Training finished after {audit['epochs']} epochs ({audit['updates']:,} updates). The selected epoch was {audit['best_epoch']}. The reloaded head reproduced its validation results. The primary comparison reuses the same 2,919 training masks and 599 validation masks as 24.a. Both pipelines count six validation misses as errors. Excluding those six gives {d['matched_coverage']['crop']['macro_f1']:.2%} macro F1 for 25 and {d['matched_coverage']['masked']['macro_f1']:.2%} for 24.a.",'',
            f"Each selected mask received a margin of 10% of its own width or height per edge, rounded to the nearest pixel. The neutral fill extends beyond the source where necessary. All 3,518 crops were checked against the masks independently. Both runs used the same frozen DINOv2 Large with Registers encoder, seed, optimizer, class weights, training-only augmentation settings, 224-pixel fit and early stopping. The first {audit['matched_epochs']} epochs have identical sampling order and transformation selections.",'',
            f"After selection, the same head scored {v['uncropped']['macro_f1']:.2%} macro F1 on the old uncropped masks and {v['original']['macro_f1']:.2%} on original photos. Neither diagnostic affected the checkpoint choice. All 631 test photos remain reserved.",'']
    save(f,'comparison.md','\n'.join(lines))
if __name__=='__main__':compare(sys.argv[1])
