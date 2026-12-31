"""Write the local five-condition analysis using only independently checked results."""
from pathlib import Path as P
import sys,html,json,hashlib
sys.path.insert(0,str(P(__file__).resolve().parent))
from backgrounds import folder,study,js,m,once
s=js(folder/'summary.json')
qa=js(folder/'verification.json')
plan=js(folder/'plan.json')
meta=js(folder/'finished.json')
z=s['results']
names=s['classes']
assert qa['status']==s['status']==meta['status']=='PASS'
assert s['matched']==599 and s['groups']==69 and s['scored_inputs']==28758
assert m.sha(folder/'predictions.csv')==qa['label_digest']
assert m.sha(folder/'plan.json')==s['plan_digest']
assert [(k,z[k]['correct']) for k in plan['primary']]==[('original',563),('neutral',461),('patch',254),('cross',5743),('external',1361)]
assert z['cross']['donor_predicted']==2107 and z['external']['matrix'][4][3]==369
assert [z[v]['decisions'] for v in plan['primary']]==[599,599,599,9584,2396]
assert qa['cross_vs_same']['worse']==66 and qa['cross_vs_same']['mean_group_change_pp']<0
def pct(q):return f'{q:.2%}'
def tag(rows):
 head,*body=rows
 def row(values,cell):
  return '<tr>'+''.join('<'+cell+'>'+html.escape(str(v))+'</'+cell+'>' for v in values)+'</tr>'
 return '<div class="scroll"><table><thead>'+row(head,'th')+'</thead><tbody>'+''.join(row(r,'td') for r in body)+'</tbody></table></div>'
def md(rows):
 cells=lambda a:'| '+' | '.join(map(str,a))+' |'
 return '\n'.join([cells(rows[0]),cells(['---']+['---:']*(len(rows[0])-1))]+[cells(r) for r in rows[1:]])
def label(k):return {'original':'Original photo','neutral':'Animal on neutral fill','patch':'Background region alone','cross':'Other-breed background','external':'Unfamiliar background','same':'Same-breed background','erased':'Whole scene, cattle removed','wide_cross':'Other breed, wider scene','wide_same':'Same breed, wider scene'}[k]
def tab(keys):
 r=[['Condition','Correct / decisions','Accuracy','Macro F1','Changed prediction']]
 for k in keys:
  q=z[k]
  r.append([label(k),f"{q['correct']:,} / {q['decisions']:,}",pct(q['accuracy']),pct(q['macro_f1']),pct(q['flip_rate'])])
 return r
main=tab(plan['primary'])
controls=tab(['same','cross','wide_same','wide_cross','erased'])
breeds=[['Breed','Photos','Original','Neutral','Background only','Other breed','Unfamiliar']]
grid=[['Animal / background']+names]
for b in names:
 breeds.append([b,s['matched_support'][b]]+[pct(z[k]['by_breed'][b]['recall']) for k in plan['primary']])
 grid.append([b]+[pct(qa['conditional_accuracy'][b][v]) for v in names])
scenes=[['External scene','Correct / 599','Accuracy','Macro F1','Changed predictions']]
credits=[]
for source in plan['external']:
 name=source['id']
 title={'broxburn':'Fields at Broxburn','village':'Village paddy field','newyork':'Small farm upstate NY','alabama':'Barn and Cattle Lot on Farm'}[name]
 r=s['external_scenes']['external_'+name]
 scenes.append([title,r['correct'],pct(r['accuracy']),pct(r['macro_f1']),r['changed']])
 credits.append(f"- [{title}]({source['source']}) by {source['credit']} · [CC0](https://creativecommons.org/publicdomain/zero/1.0/) · {name}")
d=s['changes']['cross_vs_same']
lo,hi=d['accuracy']['interval95_pp']
script=(study/'bg_template.html').read_text('utf8')
for key,tabular in [('MAIN',main),('CONTROLS',controls),('BREEDS',breeds),('GRID',grid),('SCENES',scenes)]:
 marker='__'+key+'__'
 assert script.count(marker)==1
 script=script.replace(marker,tag(tabular))
examples=(folder/'example_inputs.json').read_text('utf8')
assert len(json.loads(examples)['photos'])==15
script=script.replace('__DATA__',examples.replace('<',r'\u003c'))
once(folder/'report.html',script.encode())
notes=f"""# GoBreed | Experiment 23.c background dependency

[Open the interactive results](report.html) · [Photo comparisons](paired_photos.csv) · [Breed results](by_breed.csv) · [Prediction scores](predictions.csv) · [Verification](verification.json)

## Main finding

The classifier uses information in the surroundings. Its accuracy fell from {pct(z['same']['accuracy'])} to {pct(z['cross']['accuracy'])} when the source breed of a replacement background changed. This {abs(d['accuracy']['pp']):.2f}-point gap compares two sets of composites made by exactly the same procedure with the same animal pixels and geometry. It provides stronger evidence of sensitivity to breed-associated backgrounds than simply replacing the scene with a flat color.

The model also retains substantial animal information. With the foreground alone it classified 461 of 599 correctly. We cannot assign a fraction of the original accuracy to the animal or to the background from these measurements.

## Five conditions

{md(main)}

The 605 original validation images reproduced 569 correct predictions, 94.05% accuracy and 90.90% Macro F1. The six missing automatic masks, two Gir and four Hallikar, were excluded from every matched comparison. They were originally correct. The paired population comprises 599 photos in 69 groups, using 596 RF-DETR and three fallback YOLO masks. The official validation metrics remain unchanged.

The unit of analysis is the photograph. Every eligible photo contributed once to each of the first three conditions, 16 times to cross-breed swaps and four times to unfamiliar scenes. Accuracy weights each matched photo equally within a condition. We score the separate background variants and calculate Macro F1 from the pooled confusion matrix. We never average probabilities before selecting a breed. Repeated views do not constitute additional independent animals.

## Controls

{md(controls)}

- The 20 training backgrounds came from 20 separate groups, four per breed. Every foreground was paired with all 20, so 16 come from the other four breeds and four from the same breed. The classifier weights were held fixed and no training photo was a scored target.
- Across 3,841 errors on the 9,584 other-breed swaps, 2,107 predictions (54.86%) matched the background donor breed. If predictions were independent of donor breed on each photograph, the four equally represented alternatives would give 25% on average among wrong answers. Of 3,425 previously correct decisions lost, 1,959 switched to the donor breed.
- The 20 background regions are unfilled image rectangles screened for visible cattle. They retain texture, lighting, equipment or features of the original image source. We repeated the comparison with wider versions of the same 20 scenes. These preserve more spatial context but the digital removal of cattle can leave blurred outlines or remnants. That comparison also shows a gap of 23.31 accuracy points.
- Background-only uses a clear 4:3 region of each validation photo. Its 42.40% accuracy is below the majority-class accuracy of {279/599:.2%}. Balanced accuracy is {pct(z['patch']['balanced_accuracy'])}, compared with 20% for a fixed label over five classes with equal weighting. We also removed detected cattle from each whole scene. The whole-scene result is an additional sensitivity check because removal artifacts can be informative.
- For the primary patch check, RF-DETR and YOLO were both run at a confidence threshold of 0.20 for cattle exclusion. Their union always included the original selected mask. The selection used a 2% margin and the largest clear 4:3 rectangle, with visual inspection and extra exclusions for three regions. The original foreground masks at 0.50 were unchanged. The lower threshold was used only for excluding cattle from backgrounds.

## How consistent was the change?

The other-breed minus same-breed accuracy change was {d['accuracy']['pp']:.2f} points. The paired 95% interval was {lo:.2f} to {hi:.2f} points from 5,000 group resamples within breed. All repeats of an image stayed with their original group. Accuracy dropped in 66 groups, tied in three and increased in zero. Equal weighting of the 69 groups gives a {abs(qa['cross_vs_same']['mean_group_change_pp']):.2f}-point decline. Dropping any single group leaves a decline between 29.07 and 33.62 points.

These intervals condition on this specific checkpoint, split, donor library and source collections. They do not cover training variability, new donor backgrounds or genuine new farms.

## Recall by breed

{md(breeds)}

Tharparkar is particularly sensitive to the four external backgrounds. Of 528 Tharparkar composites, 369 were classified as Ongole. The 39 Ongole validation photos all come from Ashwin v3 and all 279 matched Gir photos come from Mendeley V1. The current manifest separates animal groups but lacks verified farm IDs. Camera style, repeated scenes and collection-specific features can all contribute.

## Accuracy by true breed and background source breed

{md(grid)}

Each diagonal entry uses four replacement scenes associated with the same breed. The remaining cells each use four scenes from one other breed. The source category is a photo label and conveys no verified region.

## External backgrounds

{md(scenes)}

These are four rural photographs outside the GoBreed split. They were cropped to remove distracting scene elements, fitted to 960 by 720 pixels and then to each animal's frame. The source hashes and crop rectangles appear in [plan.json](plan.json). The test concerns synthetic changes to the surroundings. Lighting mismatch, hard mask edges, missing shadows and errors in the target mask can affect the scores. A real unseen-farm accuracy estimate still requires independently photographed animals on held-out farms.

{chr(10).join(credits)}

## Reproduction and safeguards

The private Blackwell GPU ran inference with the frozen epoch 16 Experiment 23.c classifier and DINOv2 Large with Registers. The 605 original vectors matched all five archived probability scores exactly. The 47 diagnostic inputs per matched image include two sets of 20 donor views, four outside scenes, the neutral foreground, the background region and the erased scene. In total, {s['scored_inputs']:,} inputs were scored. The 631 test photos remained reserved. No dataset files, model weights or production settings were changed.

[GPU run record](finished.json) · [Raw arrays](responses.npz) · [Matched metrics and intervals](summary.json) · [Analysis code](../../Experiments/background23c/run_bg.py) · [Independent recount](../../Experiments/background23c/verify_bg.py) · [Groups](groups.csv)

## Recommendation

Keep Experiment 23.c as the original-image benchmark. Compare it with a classifier trained on randomized backgrounds drawn only from training groups, while preserving some original views. Reserve new backgrounds and independently labeled farm groups for evaluation. Report ordinary accuracy, Macro F1 and the same-versus-other background gap together. Do not choose settings from the reserved test images.
"""
once(folder/'analysis.md',notes.encode())
print('Report and notes ready',len(script),len(notes))
