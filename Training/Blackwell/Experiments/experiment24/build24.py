"""Build a self-contained validation report for the two completed classifier runs."""
from pathlib import Path
import sys, json, re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare24 import DISPLAY,PRIMARY,SUMMARY
from audit24 import HERE,ROOT,R,SEG,REF,js,table,save,names,sha
def pc(n):return f'{100*n:.2f}%'
def line(*cells):return '| '+' | '.join(map(str,cells))+' |'
def make(ra,rb):
    pair=R/('experiment24-pair-'+rb.split('-')[-1])
    data=js(pair/'comparison.json')
    assert data['status']=='PASS' and data['ids']['a']==ra and data['ids']['b']==rb
    m=data['metrics']
    t=data['training']
    groups=table(pair/'per_group.csv')
    rows=table(pair/'paired_predictions.csv')
    sub=data['correct_by_subset']
    views=t['b']['view_totals']
    history={}
    for k in ['a','b']:
        f=R/data['ids'][k]
        assert js(f/'audit.json')['status']=='PASS'
        history[k]=[dict(epoch=r['epoch'],lr=r['lr'],f1=r['val']['macro_f1'],acc=r['val']['accuracy'],
                        loss=r['val']['loss'],train=r['train']['loss'],weighted=r['train']['weighted_loss'],
                        augmented=r['train']['augmented'],masked=r['train']['masked'],original=r['train']['original'],
                        patience=r['patience']) for r in js(f/'epochs.json')]
    top=max(PRIMARY,key=lambda k:m[k]['macro_f1'])
    best=max(['a','b'],key=lambda k:m[k]['macro_f1'])
    text=['# GoBreed | Experiment 24','','[Interactive validation results](report.html) · [Paired predictions](paired_predictions.csv) · [Per-breed scores](per_breed.csv) · [Group results](per_group.csv) · [Detailed metrics](comparison.json)','',
        f"**{DISPLAY[best]}** obtained the higher validation macro F1 of the two new runs at {pc(m[best]['macro_f1'])}. The highest validation macro F1 across the primary runs in this comparison was {pc(m[top]['macro_f1'])} for {DISPLAY[top]}.",
        '',"For these 605 validation photos, Experiment 24.a used the fine-tuned segmentation pipeline for both training and validation. Experiment 24.b trained with one independent choice per photo and epoch, then validated on full photos. Each checkpoint was selected using its primary input only. Both were evaluated on the other input afterward.",'',
        '## Primary results','',line('Run','Correct','Accuracy','Macro F1','Hallikar recall','Gir recall','Ongole recall','Best epoch'),
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in PRIMARY:
        x=m[k]
        text.append(line(DISPLAY[k],f"{x['correct']}/605",pc(x['accuracy']),pc(x['macro_f1']),
                   *[pc(x['breeds'][b]['recall']) for b in ['Hallikar','Gir','Ongole']],data['visits'][k]))
    text+=['','## Changes on the same photos','']
    for key in ['a_vs_seg','b_vs_exp23c','b_vs_a']:
        d=data['paired'][key]
        lo,hi=d['interval_pp']['macro_f1']
        text.append(f"- **{DISPLAY[d['new']]} compared with {DISPLAY[d['reference']]}** corrected {d['corrected']} prior errors and lost {d['lost']} prior correct classifications. The accuracy change was {d['accuracy_pp']:+.2f} percentage points and the macro F1 change was {d['f1_pp']:+.2f} points (95% interval {lo:+.2f} to {hi:+.2f}).")
    text+=['','The 95% intervals use 5,000 paired resamples of whole validation groups within breed. They reflect this one validation split and seed 42. They omit variation in training seeds and checkpoint selection. The primary comparison between 24.a and 24.b also changes the validation input. The rows below separate the two input types.',
         '','## Same-input comparisons after selection','',
         line('Training','Full photos correct','Full macro F1','Masked correct','Masked macro F1'),'|---|---:|---:|---:|---:|']
    for key,x,y in [('24.a','a_full','a'),('24.b','b','b_mask')]:
        text.append(line(key,f"{m[x]['correct']}/605",pc(m[x]['macro_f1']),f"{m[y]['correct']}/605",pc(m[y]['macro_f1'])))
    text+=['','The masked pipeline produced a mask for 599 of 605 photos. The six missing masks (four Hallikar, two Gir) each count as one validation error. On the 599 photos covered by masks, primary macro F1 was '+pc(data['matched_mask_available']['a']['macro_f1'])+' for 24.a and '+pc(data['matched_mask_available']['b']['macro_f1'])+' for 24.b.',
          '','## Breed and group results','',line('Breed','Support','23.c correct','Tuned B correct','24.a correct','24.b correct','24.a F1','24.b F1'),'|---|---:|---:|---:|---:|---:|---:|---:|']
    for breed in names:
        text.append(line(breed,m['a']['breeds'][breed]['support'],*[m[k]['breeds'][breed]['correct'] for k in SUMMARY],
                         pc(m['a']['breeds'][breed]['f1']),pc(m['b']['breeds'][breed]['f1'])))
    text+=['',line('Subset','Photos','23.c correct','Tuned B correct','24.a correct','24.b correct'),'|---|---:|---:|---:|---:|---:|']
    for key,title in [('Hallikar 3','Hallikar 3'),('previous_21','Prior Hallikar-to-Bargur errors'),('Gir 3','Gir 3'),('Tharparkar 9','Tharparkar 9'),('multiple','Multiple mask candidates'),('remaining','Outside Hallikar 3 and Gir 3')]:
        text.append(line(title,sub[key]['images'],*[sub[key][k] for k in SUMMARY]))
    text+=['','The 21 prior errors are included in Hallikar 3. Repeated views of the same animal are correlated. The subsets overlap and should not be added together.',
           '','## Training checks','',
           'Both runs used the same frozen DINOv2 Large with Registers, freshly initialized linear head, training order and seed. On-the-fly transforms used the Experiment 22 sampler and Experiment 23.c training class weights, exponent 0.75. Validation was unaugmented and unweighted. AdamW used batches of 32 and cosine decay from 0.001 toward 0.00001 over a maximum of 30 epochs. Early stopping monitored validation macro F1 with a minimum of 10 epochs and patience of 7. Lower validation loss broke exact F1 ties.',
           '',f"24.a used 2,919 masked training photos per epoch and excluded nine missing masks from the gradient. 24.b covered all 2,928 photos per epoch. Across training 24.b used {views['masked']:,} masked and {views['original']:,} full views ({pc(views['masked_fraction'])} masked). All nine missing-mask photos used originals. These counts include repeated presentations across epochs.",
           '','The saved classifier heads reproduced the winning validation results. The audit regenerated every augmentation and view choice and checked the fixed split, checkpoint hashes and group separation. All 631 test photos remain reserved.']
    for k in ['a','b']:
        ident=data['ids'][k]
        text+=['',f"**Experiment 24.{k}** finished after {t[k]['epochs']} epochs ({t[k]['updates']:,} updates) and selected epoch {t[k]['best_epoch']}.",
               '',f"[Best checkpoint](../../Checkpoints/{ident}/best.pt) · [Head weights](../../Checkpoints/{ident}/best_head.safetensors) · [History](../{ident}/history.csv) · [Input counts](../{ident}/input_history.csv) · [Verification](../{ident}/audit.json)"]
    text+=['','[Procedure and scripts](../../Experiments/experiment24/README.md)','']
    save(pair,'comparison.md','\n'.join(text))
    payload=dict(results=data,history=history,photos=rows,groups=groups)
    template=(HERE/'report_template.html').read_text('utf-8')
    assert template.count('__DATA__')==1
    save(pair,'report.html',template.replace('__DATA__',json.dumps(payload,ensure_ascii=True,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')))
    print('Report saved',pair,top,best)
if __name__=='__main__':make(*sys.argv[1:])
