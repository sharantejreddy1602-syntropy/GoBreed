"""A local index of matched validation decisions and their source photos."""
import sys,html
from urllib.parse import quote
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit25 import R,SPLIT,SEG,table,names,save,js,sha
e=html.escape
def report(run):
    dest=R/run
    assert dest.resolve()==dest and dest.parent==R and dest.name.startswith('experiment25-s42-')
    comp=js(dest/'comparison.json')
    verification=js(dest/'verified.json')
    audit=js(dest/'audit.json')
    scores=comp['metrics']
    a,b=scores['masked'],scores['crop']
    rows=table(dest/'paired_predictions.csv')
    assert len(rows)==605 and all(x['run']==run and x['status']=='PASS' and x['test_images_used']==0 for x in (audit,verification,comp))
    pair=comp['paired']['masked']
    lo,hi=pair['paired_interval_pp']['macro_f1']
    def head(*values):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in values)+'</tr></thead><tbody>'
    def tr(*values):
        return '<tr>'+''.join('<td>'+str(x)+'</td>' for x in values)+'</tr>'
    end='</tbody></table></div>'
    def pct(x):return f'{x:.2%}'
    def pp(x):return f'{x:+.2f}'
    both=comp['all_photos']
    gained,lost=both['gained'],both['lost']
    htmlpage="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GoBreed | Experiment 25 validation</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px clamp(16px,4vw,52px) 60px;max-width:1060px;background:#faf9f4;color:#17372f;font:16px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2{font:normal 30px/1.1 Georgia,serif;letter-spacing:-.02em;margin:32px 0 10px}h1{font-size:clamp(34px,5vw,56px);margin-top:20px}p{max-width:84ch;margin:10px 0}
header{border-top:6px solid #153d36;padding-top:14px}header b{letter-spacing:.14em;font-size:12px}nav{display:flex;flex-wrap:wrap;gap:8px 22px;margin-top:18px}a{color:#066856;text-underline-offset:3px}
.scroll{max-width:100%;overflow:auto;border:1px solid #d7ded5;border-radius:8px;background:white;margin:12px 0}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:15px}td,th{text-align:right;border-bottom:1px solid #e0e4db;padding:9px 13px}
td:first-child,th:first-child{text-align:left}tr:last-child td{border:0}th{background:#e8efe8;color:#33564b;font-weight:600;font-size:13px}
.feature tr:last-child{background:#143f37;color:white;font-weight:600}small{display:block;color:#4d6059;font-size:14px}
summary{padding:10px 0;cursor:pointer;font-weight:600}details{border-top:1px solid #ccd7cc}details .scroll{max-height:425px;margin-top:0}details thead{position:sticky;top:0}footer{margin-top:34px;border-top:1px solid #ccd7cc;padding-top:16px}
</style>
<header><b>GOBREED &nbsp; / &nbsp; EXPERIMENT 25 &nbsp; / &nbsp; VALIDATION</b>
<h1>Does a tighter crop help?</h1>
<p>Both classifiers see the same segmented animals. Experiment 25 adds a margin of 10% on each side of the mask and fits the crop to 224 × 224 pixels. Experiment 24.a keeps the full frame.</p>
<nav><a href="#photos">Inspect predictions</a><a href="../../Experiments/experiment25/crop_examples.html">Crop examples</a><a href="paired_predictions.csv">All predictions</a><a href="history.csv">Training history</a><a href="audit.json">Verification</a></nav></header>"""
    htmlpage+='<div class="feature">'+head('Validation input','Epoch','Correct','Accuracy','Macro F1')
    for key,title,epoch in [('raw','23.c · original photos',js(R/'experiment23c-s42-20261228T133317Z'/'verified.json')['best_epoch']),('masked','24.a · full masks',js(R/'experiment24a-s42-20261230T072518Z'/'verified.json')['best_epoch']),('crop','25 · cropped masks',verification['best_epoch'])]:
        m=scores[key]
        htmlpage+=tr(title,epoch,str(m['correct'])+' / 605',pct(m['accuracy']),pct(m['macro_f1']))
    htmlpage+=end+'</div>'
    htmlpage+=f"""<p>Compared with 24.a, cropping changed Macro F1 by <strong>{pp(pair['delta_macro_f1_pp'])} percentage points</strong> and accuracy by {pp(pair['delta_accuracy_pp'])} points. It corrected {gained} previous errors and lost {lost} previously correct predictions.</p>
<small>The paired 95% interval for the Macro F1 change runs from {pp(lo)} to {pp(hi)} points. This estimate resamples whole animal groups within breeds 5,000 times. It covers one validation split and one training seed.</small>
<h2>Which breeds changed?</h2>"""
    htmlpage+=head('Breed','Photos','24.a correct','25 correct','24.a F1','25 F1','Change in points')
    for n in names:
        p,q=a['breeds'][n],b['breeds'][n]
        htmlpage+=tr(n,p['support'],p['correct'],q['correct'],pct(p['f1']),pct(q['f1']),pp(100*(q['f1']-p['f1'])))
    htmlpage+=end+'<h2>What did Experiment 25 predict?</h2><small>Read each row from the true breed to its predicted breeds. Missing masks count as errors in both masked models.</small>'
    htmlpage+=head('True breed',*names,'No mask')+''.join(tr(n,*[('<strong>'+str(k)+'</strong>') if i==j else str(k) for j,k in enumerate(r)]) for i,(n,r) in enumerate(zip(names,b['confusion_matrix'])))+end
    htmlpage+='<h2 id="photos">Inspect the changes</h2><p>Open a row below to see individual validation results. Photo links use the local GoBreed working split. Scale is the size of the animal after cropping relative to its size using the full frame.</p>'
    buckets={'Corrected by 25':[],'Previously correct, now wrong':[],'Wrong in both with masks':[],'No mask in either run':[],'Correct in both':[]}
    for r in rows:
        src=SPLIT/r['relative_path']
        assert src.resolve()==src and src.is_relative_to(SPLIT/'val') and sha(src)==r['sha256']
        link='<a href="../../../../Working%20Split/'+quote(r['relative_path'])+'">'+e(src.name)+'</a>'
        if r['method']=='miss':ix=3
        elif r['change']=='1':ix=0
        elif r['change']=='-1':ix=1
        elif r['crop']==r['breed']:ix=4
        else:ix=2
        scale=('%.2f×'%float(r['scale'])) if r['scale'] else '—'
        row=tr(link,e(r['split_group']),r['breed'],r['masked'],r['crop'],scale)
        buckets[list(buckets)[ix]].append(row)
    assert len(list(buckets.values())[0])==gained and len(list(buckets.values())[1])==lost and len(list(buckets.values())[3])==6
    for title,block in buckets.items():
        htmlpage+=f'<details><summary>{title} · {len(block)}</summary>'+head('Photo','Group','True breed','24.a','25','Scale')+''.join(block)+end+'</details>'
    htmlpage+=f"""<footer><small>Seed 42 · 69 validation groups · {verification['epochs']} epochs · {verification['updates']:,} updates · 631 reserved test photos</small>
<p>The selected head reproduced its validation results after reloading. Its Macro F1 was {pct(scores['uncropped']['macro_f1'])} on uncropped masks and {pct(scores['original']['macro_f1'])} on original photos in two post-selection checks.</p>
<a href="../../Experiments/experiment25/README.md">Procedure</a> &nbsp; <a href="group_results.csv">Results by group</a> &nbsp; <a href="comparison.md">Full comparison</a></footer></html>"""
    save(dest,'report.html',htmlpage)
    print('Report',len(rows),[len(x) for x in buckets.values()])
if __name__=='__main__':report(sys.argv[1])
