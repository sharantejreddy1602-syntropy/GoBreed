"""Generate a self-contained comparison, with diagnostic examples and validation predictions."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mask_io as m
import compare as c
from mask_audit import paths,save

def pct(x):
    return f'{100*x:.2f}%'

def run(tag):
    old,new=paths(tag)
    a=c.js(new/'audit.json')
    meta=c.js(new/'verified.json')
    examples=c.js(new/'examples.json')
    history=c.js(new/'epochs.json')
    rows=m.table(new/'three_way_predictions.csv')
    assert a['status']=='PASS' and a['test_images_used']==0 and len(rows)==605
    scores=a['metrics']
    labs=dict(baseline='Experiment 21 / full photo',original='Original Approach B',tuned='Fine-tuned Approach B')
    original=scores['original']
    cur=scores['tuned']
    sub=a['subsets']
    paired=a['paired']
    bt=a['bootstrap_95_pp']
    def delta(k,s):
        return 100*(cur[s]-scores[k][s])
    text=['# GoBreed | Approach B with fine-tuned RF-DETR Seg 2XL','',
          'Validation only. Same 605 photos in 69 groups, seed 42. All 631 classification test photos remain reserved.','',
          '[Explore predictions and examples](report.html) | [Paired predictions](three_way_predictions.csv) | [Breed metrics](three_way_breeds.csv) | [Results by group](three_way_groups.csv) | [Verification](audit.json)','',
          '| Pipeline | Correct | Accuracy | Macro F1 | No prediction |','|---|---:|---:|---:|---:|']
    for k,v in scores.items():
        text.append(f"| {labs[k]} | {v['correct']}/605 | {pct(v['accuracy'])} | {pct(v['macro_f1'])} | {605-v['classified']} |")
    text+=['','## Paired changes','']
    for k in ('original','baseline'):
        lo,hi=bt[k]['macro_f1']
        l,h=bt[k]['accuracy']
        text.append(f"- Against {labs[k]}, macro F1 changed by {delta(k,'macro_f1'):+.2f} percentage points (95% interval {lo:+.2f} to {hi:+.2f}) and accuracy by {delta(k,'accuracy'):+.2f} points ({l:+.2f} to {h:+.2f}).")
    text+=['',f"Of all 605 photos, {paired['newly_correct']} became correct and {paired['newly_wrong']} became incorrect compared with the original Approach B. The other {paired['both_correct']} remained correct and {paired['both_wrong']} remained incorrect or unclassified.",
        '',f"Both segmentation pipelines covered {sub['covered_by_both']['n']} photos. Correct classifications in that subset changed from {sub['covered_by_both']['original']} to {sub['covered_by_both']['tuned']}. Of the {sub['recovered']['n']} newly covered photos, {sub['recovered']['tuned']} were classified correctly. Both pipelines missed {sub['both_abstained']['n']} photos.",
        '',"Intervals use 5,000 paired bootstrap draws of whole validation groups within each breed. They describe sampling variation on these validation groups. Model selection and variation across training seeds are outside their scope.",
        '', '## Per-breed validation results','',
        '| Breed | Photos | Exp 21 correct | Original B correct | Tuned B correct | Exp 21 F1 | Original B F1 | Tuned B F1 | Tuned precision | Tuned recall |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for b in c.names:
        v=[scores[k]['breeds'][b] for k in labs]
        text.append('| '+' | '.join([b,str(v[0]['support'])]+[str(t['correct']) for t in v]+[pct(t['f1']) for t in v]+[pct(v[-1][k]) for k in ['precision','recall']])+' |')
    text+=['','## Mask generation','',
         '| Run | Split | RF-DETR | YOLO fallback | No mask |','|---|---|---:|---:|---:|']
    for k,ms in a['masks'].items():
        for split,s in ms.items():
            text.append(f"| {labs[k]} | {split} | {s.get('rf',0)} | {s.get('yolo',0)} | {s.get('miss',0)} |")
    text+=['','The segmenter used the GoBreed epoch 6 checkpoint. All 250 segmentation development photos came from the classifier training split. Inference used the original confidence cutoff of 0.50, largest mask with score as tiebreaker, YOLO26x-seg fallback and a neutral background without cropping. Training omitted missing masks from the gradient. Each validation miss counted as an error.',
         '',f"On {sub['multiple_tuned']['n']} validation images the tuned pipeline returned multiple candidate masks. The interactive report shows every missing mask and all {sub['both_mask_overlap_below_half']['n']} pairs with less than 50% intersection over union. A different animal can win the largest-mask comparison in a multi-animal scene. Agreement between predictions cannot establish segmentation accuracy without independent ground truth.",
         '','## Classifier and verification','',
         f"Same frozen DINOv2 Large with Registers backbone and initial linear head as Experiment 21 and original B. Input size 224, batch 32, unweighted cross-entropy, no augmentation, AdamW and cosine schedule from 0.001 to 0.00001. Up to 30 epochs, minimum 10, patience 7 on validation macro F1. Lower loss breaks ties. The run finished after {a['epochs']} epochs and {a['updates']:,} updates. The saved epoch {a['best_epoch']} classifier reproduced the selected validation predictions.",
         '',f"Run ID  \n{tag}",'',f"[Best head](../../Checkpoints/{tag}/best_head.safetensors) | [Training history](history.csv) | [Automatic masks](masks.csv) | [Missing masks](missing_masks.csv) | [Training check](verified.json) | [Reproduction steps](../../Experiments/approach_b_tuned/README.md)",'']
    save(new/'comparison.md','\n'.join(text))
    data=dict(a=a,labels=labs,breeds=c.names,history=[[h['epoch'],h['val']['macro_f1'],h['val']['accuracy']] for h in history],
              rows=rows,examples=examples,reason=meta['reason'])
    tmpl=(m.HERE/'template.html').read_text('utf-8')
    assert tmpl.count('__PAYLOAD__')==1
    payload=json.dumps(data,ensure_ascii=True,separators=(',',':')).replace('<',r'\u003c')
    save(new/'report.html',tmpl.replace('__PAYLOAD__',payload))
    print('Report',new/'report.html',(new/'report.html').stat().st_size)
if __name__=='__main__':
    run(sys.argv[1])
