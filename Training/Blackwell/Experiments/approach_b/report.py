"""Build the offline validation comparison from audited predictions."""
from pathlib import Path
import json,csv,sys,html,os
from urllib.parse import quote
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def read(p):
    return json.loads(p.read_bytes())
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
def save(path,s):
    b=s.encode('utf8')
    assert path.resolve()==path
    if not path.exists():
        with path.open('xb') as f:
            f.write(b)
    assert path.read_bytes()==b
def pct(x):
    return f'{x*100:.2f}%'
def pp(x):
    return f'{x*100:+.2f}'
def name(x):
    return {'baseline':'Experiment 21','approach_b':'Approach B','routed':'B with photo fallback',
          'baseline_matched':'Experiment 21 on matched photos','approach_b_matched':'B on matched photos',
          'experiment23c':'Experiment 23.c'}[x]

def build(run):
    assert run.startswith('approach-b-s42-') and Path(run).name==run
    out=ROOT/'Results'/run
    d=read(out/'comparison.json')
    assert d['status']=='PASS' and d['run']==run
    v=d['metrics']
    a,b,r=v['baseline'],v['approach_b'],v['routed']
    cv=read(out/'verified.json')
    pairs=table(out/'paired_predictions.csv')
    breeds=list(a['breeds'])
    base=ROOT/'Results'/d['baseline']
    counts=d['counts']
    nt=counts['train']['rf']+counts['train']['yolo']
    nv=b['classified']
    missed=605-nv
    delta=b['macro_f1']-a['macro_f1']
    best=d['selected_epoch']
    total=d['epochs']
    change=d['paired']
    gap=r['correct']-b['correct']
    masked=v['approach_b_matched']
    unmasked=v['baseline_matched']
    loss_delta=masked['correct']-unmasked['correct']
    o=a['breeds']['Ongole']
    q=b['breeds']['Ongole']
    heading=('Full photos lead on macro F1' if delta<0 else 'Automatic masks lead on macro F1' if delta>0 else 'The methods tie on macro F1')
    summary=(f"Approach B got {b['correct']} of 605 validation photos right. Experiment 21 got {a['correct']} right. "
             f"Of the {missed} photos with no mask, the original classifier correctly identified {gap}. "
             f"On the {nv} photos both could classify, the difference was {loss_delta:+d} correct for Approach B.")
    def cluster(label,pred):
        wrong=[p for p in pairs if p['breed']==label and p['approach_b']==pred]
        ids=set(r['split_group'] for r in wrong)
        group=max(sorted(ids),key=lambda key:sum(p['split_group']==key for p in wrong))
        g=[r for r in pairs if r['split_group']==group]
        before=sum(r['baseline']==label for r in g)
        after=sum(r['approach_b']==label for r in g)
        count=sum(r['approach_b']==pred for r in g)
        return (f"{group} accounted for {count} of {len(wrong)} {label} photos predicted as {pred}. "
                f"In that group, Experiment 21 got {before} of {len(g)} right and Approach B got {after}.")
    focus=cluster('Hallikar','Bargur')+' '+cluster('Tharparkar','Ongole')
    policy=(f"RF-DETR Seg 2XL ran first. YOLO26x-seg ran only if RF-DETR returned no nonempty cow mask at 0.50 confidence. "
            f"The largest detected cow mask won, with confidence breaking ties. The pipeline replaced the background with the rounded RGB channel means (124, 116, 104) and kept the original framing. "
            f"The run used only new predictions, with zero manual corrections. In {d['multiple_candidates']} validation photos the selected model produced several candidates. It may have selected a different animal from the intended one.")
    note=(f"Training used {nt:,} segmented images. The {counts['train']['miss']} photos without a mask contributed no gradient. The original batch order and 92 updates per epoch were preserved. "
          f"All 605 validation assignments determined the checkpoint. Missing masks counted as incorrect and as false negatives for their true breed. Cross-entropy used available masks only. "
          f"The photo fallback uses the recorded Experiment 21 prediction only for a missing mask. This is a retrospective estimate. It had no influence on training or checkpoint selection.")
    train=(f"Blackwell trained a fresh seed-42 linear head on frozen DINOv2 Large with Registers features. Experiment 21 supplied the five-class order, 224 px preprocessing, unweighted loss, AdamW settings and cosine schedule. Neither run used augmentation. "
           f"The run ended at epoch {total} ({cv['reason'].replace('_',' ')}). The exported epoch {best} head reproduced the validation confusion matrix and loss within the audit tolerance. All 631 test photos stayed reserved.")
    ci=d['bootstrap']['delta_percentage_points']['approach_b']['macro_f1']
    caveat=(f"One run per method. The same 69 validation groups were used for checkpoint selection and comparison. "
            f"Resampling whole groups within breed 5,000 times gave a descriptive 95% range of {ci[0]:+.2f} to {ci[1]:+.2f} percentage points for the macro F1 change. This does not cover retraining variability or performance on other farms.")
    rows=['baseline','approach_b','routed','baseline_matched','approach_b_matched','experiment23c']
    md=[f'# GoBreed | {heading}','',summary,'',
        '| Validation method | Correct | Accuracy | Macro F1 | Ongole recall | Ongole precision | Ongole F1 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for k in rows:
        s=v[k]
        z=s['breeds']['Ongole']
        md.append(f"| {name(k)} | {s['correct']} / {s['images']} | {pct(s['accuracy'])} | {pct(s['macro_f1'])} | {pct(z['recall'])} | {pct(z['precision'])} | {pct(z['f1'])} |")
    md+=['',f"On the full validation set the macro F1 change was {pp(delta)} percentage points. Accuracy changed by {pp(b['accuracy']-a['accuracy'])} points. Approach B corrected {change['newly_correct']} baseline errors and lost {change['newly_wrong']} previously correct predictions. Experiment 23.c used augmentation and weighting, so it is included only for context.",
         '','## Breed results','',
         '| True breed | Photos | 21 correct | B correct | No mask | 21 F1 | B F1 | F1 change in points |',
         '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for breed in breeds:
        s=a['breeds'][breed]
        t=b['breeds'][breed]
        md.append(f"| {breed} | {s['support']} | {s['correct']} | {t['correct']} | {t['abstained']} | {pct(s['f1'])} | {pct(t['f1'])} | {pp(t['f1']-s['f1'])} |")
    md+=['',focus,'','## Protocol','',policy,'',note,'',train,'',caveat,'',f"Run ID \u2014 {run}",'',
         '[Offline report](report.html) | [Per-photo results](paired_predictions.csv) | [Per-group results](paired_groups.csv) | [No mask](missing_masks.csv) | [Checkpoint verification](verified.json)','']
    save(out/'comparison.md','\n'.join(md))
    def curve(folder):
        return [round(float(z['val_macro_f1'])*100,4) for z in table(folder/'history.csv')]
    slim=[{k:t[k] for k in ['relative_path','breed','split_group','baseline','approach_b','method','outcome','candidates','sha256']} for t in pairs]
    source='../../../../Working%20Split/' if os.name=='nt' else '../../Dataset/Working%20Split/'
    blob=dict(scores=v,names={k:name(k) for k in rows},breeds=breeds,rows=slim,source=source,best=best,
              history=[curve(base),curve(out)],change=change,delta=pp(delta),run=run)
    page=HTML.replace('_DATA_',json.dumps(blob,separators=(',',':')).replace('<','\\u003c'))
    for k,s in dict(HEADING=heading,SUMMARY=summary,POLICY=policy,NOTE=note,FOCUS=focus,TRAIN=train,CAVEAT=caveat,
                    RUN=run,BASE=d['baseline'],BEST=str(best),EPOCHS=str(total),NEW=str(change['newly_correct']),
                    LOST=str(change['newly_wrong']),MASKS=str(nv),NG=str(nt),MISSING=str(missed)).items():
        page=page.replace('_'+k+'_',html.escape(s))
    save(out/'report.html',page)
    print(out/'report.html')

HTML=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GoBreed | Automatic whole-animal masks</title>
<style>
:root{--ink:#172f31;--dim:#516563;--a:#385ca3;--b:#007560;--m:#8c452c;--line:#dce3df}
*{box-sizing:border-box}body{margin:0;background:#f5f6f2;font:16px/1.5 system-ui,Segoe UI,sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
main,header div{max-width:1120px;margin:auto;padding:0 24px}header{background:#112e2e;color:#ecf5eb;padding:32px 0 38px}
small,.eyebrow{font-size:12px;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
.eyebrow{color:#95dec6;display:flex;gap:18px;justify-content:space-between;flex-wrap:wrap}
h1,h2,p{margin:0}h1{font:500 clamp(30px,4.5vw,50px)/1.12 Georgia,serif;letter-spacing:-.02em;margin:25px 0 12px}
h2{font-size:22px;letter-spacing:-.025em;margin-bottom:12px}h3{font-size:16px;margin:0}
header p{max-width:79ch;color:#d3e6df;font-size:17px}
a{color:var(--b);text-underline-offset:3px}main{padding-bottom:50px}
nav{display:flex;flex-wrap:wrap;gap:8px 20px;padding:19px 0;font-size:14px}
section{padding:23px;background:white;border:1px solid var(--line);border-radius:12px;min-width:0}
section,.cols{margin-bottom:18px}.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}.cols section{margin:0}
p{color:var(--dim);max-width:94ch}p+p,table+p{margin-top:12px}
#top{display:grid;grid-template-columns:repeat(4,1fr);margin:0 0 20px;padding:0;list-style:none;gap:12px}
#top li{padding:0 15px;border-left:3px solid #b9cbc5}#top b{display:block;font-size:30px;font-weight:650;letter-spacing:-.04em}
#top small{color:var(--dim);letter-spacing:.055em}#top span,.note{color:var(--dim);font-size:14px}
.scroll{overflow-x:auto}table{width:100%;font-size:14px;border-spacing:0;white-space:nowrap}
td,th{text-align:right;padding:9px;border-bottom:1px solid var(--line)}
th{font-size:12px;font-weight:650;letter-spacing:.012em;color:var(--dim);background:#f1f5f3}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#edf6f0}
tfoot td{font-weight:600}#scores tr:nth-child(2),#scores tr:nth-child(5){background:#ebf7f2}
#scores tr:nth-child(4) td,#scores tr:nth-child(6) td{border-top:2px solid #b6ccc4}
.up{color:var(--b);font-weight:700}.down{color:var(--m);font-weight:700}
label{font-size:13px;font-weight:600;color:var(--dim)}select,button{font:inherit;color:var(--ink);background:white;padding:7px 10px;border:1px solid #b6c7bf;border-radius:6px;cursor:pointer}
select{margin-left:6px}.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;justify-content:space-between;margin:8px 0 14px}
#matrix td,#matrix th{padding:8px 5px;font-size:12px}
#trend{display:block;width:100%;margin-bottom:8px}.note{margin:12px 0 0}
details{padding-top:12px;border-top:1px solid var(--line);margin-top:12px}summary{cursor:pointer;font-weight:600;margin-bottom:10px}
footer{color:var(--dim);font-size:13px;word-break:break-word}button:disabled{opacity:.4;cursor:default}
@media(max-width:960px){.cols{grid-template-columns:1fr}#top{grid-template-columns:1fr 1fr}}
@media(max-width:650px){main,header div{padding-left:12px;padding-right:12px}section{padding:16px 12px}#top li{padding:0 8px}#top b{font-size:24px}#top small{font-size:11px}.controls{justify-content:start}h2{font-size:20px}}
</style></head>
<body><header><div><div class="eyebrow" style="padding:0"><span>GoBreed &nbsp; / &nbsp; Approach B</span><span>29 Dec 2026 &nbsp; / &nbsp; Validation only</span></div>
<h1>_HEADING_</h1><p>_SUMMARY_</p></div></header>
<main>
<nav><a href="#methods">Comparison</a><a href="#bybreed">Breeds</a><a href="#errors">Confusion matrix</a><a href="#photos">Photo explorer</a><a href="#audit">Method &amp; files</a></nav>
<section id="methods"><ul id="top"></ul>
<div class="scroll"><table><thead><tr><th>Validation input</th><th>Correct</th><th>Macro F1</th><th>Accuracy</th><th>Ongole recall</th><th>Ongole F1</th></tr></thead><tbody id="scores"></tbody></table></div>
<p class="note">The first three rows cover all 605 photos. The next two compare the same _MASKS_ photos with masks. Experiment 23.c also used augmentation and class weights, so it provides context only. Differences use unrounded scores.</p></section>
<section id="bybreed"><div class="controls"><h2>Results by breed</h2><label>Compare with Experiment 21<select id="method"><option value="approach_b">Automatic masks</option><option value="routed">Masks with photo fallback</option><option value="approach_b_matched">Matched photos only</option></select></label></div>
<div class="scroll"><table><thead><tr><th>Breed</th><th>Photos</th><th>21 correct</th><th>B correct</th><th>21 recall</th><th>B recall</th><th>21 precision</th><th>B precision</th><th>21 F1</th><th>B F1</th><th>F1 change (pp)</th></tr></thead><tbody id="breeds"></tbody></table></div>
<p class="note"><strong>_FOCUS_</strong></p><p class="note">A photo without a mask counts as incorrect for Approach B. The fallback uses the original classifier only on these photos. Macro F1 gives each of the five breeds equal weight.</p></section>
<div class="cols">
<section id="errors"><h2>Where predictions went wrong</h2>
<div class="controls"><label>Method<select id="cm"><option value="approach_b">Approach B</option><option value="baseline">Experiment 21</option><option value="routed">B with photo fallback</option><option value="experiment23c">Experiment 23.c</option></select></label></div>
<div class="scroll"><table id="matrix"></table></div>
<p class="note">Rows show the true breed. Columns show the prediction. A dash in the last column means no missed masks.</p></section>
<section><h2>Validation macro F1 by epoch</h2>
<div class="note" style="margin:0"><b style="color:var(--a)">&#9679; Experiment 21</b> &nbsp; <b style="color:var(--b)">&#9679; Approach B</b></div>
<svg id="trend" viewBox="0 0 470 240" role="img" aria-label="Validation macro F1 by epoch. Approach B selected epoch _BEST_ of _EPOCHS_."></svg>
<p class="note">Markers show the selected checkpoints. Approach B selected epoch _BEST_ of _EPOCHS_. <a href="history.csv">All epochs</a></p></section></div>
<section id="photos"><h2>Compare individual validation photos</h2>
<p>Approach B fixed _NEW_ errors and missed _LOST_ photos that Experiment 21 got right. Links open private local files. A dash indicates a missing mask.</p>
<div class="controls"><label>Show<select id="outcome"><option value="changes">Changed correctness</option><option value="newly_correct">Newly correct</option><option value="newly_wrong">Newly wrong</option><option value="miss">Missing masks</option><option value="both_wrong">Both wrong</option><option value="all">All photos</option></select></label><label>Breed<select id="breed"><option value="all">All breeds</option></select></label><label>Mask source<select id="origin"><option value="all">All</option><option value="rf">RF-DETR</option><option value="yolo">YOLO</option><option value="miss">No mask</option></select></label></div>
<div class="scroll"><table><thead><tr><th>Group</th><th>Breed</th><th>Experiment 21</th><th>Approach B</th><th>Source</th><th>Candidates</th><th>Photo</th><th>Mask</th></tr></thead><tbody id="photosbody"></tbody></table></div>
<div class="controls"><span id="page" aria-live="polite"></span><div><button id="prev">Previous</button> <button id="next">Next</button></div></div></section>
<section id="audit"><h2>How to read this run</h2><p>_TRAIN_</p><p>_CAVEAT_</p>
<details><summary>Mask selection and missing photos</summary><p>_POLICY_</p><p>_NOTE_</p></details>
<nav><a href="comparison.md">Summary</a><a href="paired_predictions.csv">Photo pairs</a><a href="paired_groups.csv">Groups</a><a href="missing_masks.csv">Missing masks</a><a href="masks.csv">Mask index</a><a href="settings.json">Settings</a><a href="verified.json">Checkpoint replay</a><a href="comparison.json">Audit</a><a href="../../Checkpoints/_RUN_/best_head.safetensors">Best head</a></nav></section>
<footer>GoBreed &nbsp; / &nbsp; _RUN_ &nbsp; / &nbsp; Compared with _BASE_</footer></main>
<script>
const d=_DATA_;

const $=id=>document.getElementById(id), v=d.scores, pct=x=>(100*x).toFixed(2)+'%', td=x=>'<td>'+x+'</td>', tr=x=>'<tr>'+x.map(td).join('')+'</tr>';
const safe=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const delta=x=>'<span class="'+(x<0?'down':'up')+'">'+(x>0?'+':'')+(100*x).toFixed(2)+'</span>';
const a=v.baseline,b=v.approach_b;
$('top').innerHTML=[['Macro F1',pct(b.macro_f1),delta(b.macro_f1-a.macro_f1)+' points'],['Accuracy',pct(b.accuracy),delta(b.accuracy-a.accuracy)+' points'],['Ongole recall',pct(b.breeds.Ongole.recall),b.breeds.Ongole.correct+' of 39 correct'],['Mask coverage',pct(b.classified/b.images),'_MASKS_ of 605 photos']].map(k=>'<li><small>'+k[0]+'</small><b>'+k[1]+'</b><span>'+k[2]+'</span></li>').join('');
$('scores').innerHTML=Object.keys(d.names).map(k=>{let s=v[k];return tr([d.names[k],s.correct+' / '+s.images,pct(s.macro_f1),pct(s.accuracy),pct(s.breeds.Ongole.recall),pct(s.breeds.Ongole.f1)])}).join('');
function renderBreeds(){
 const k=$('method').value, ref=k.endsWith('matched')?v.baseline_matched:a;
 $('breeds').innerHTML=d.breeds.map(breed=>{const x=ref.breeds[breed],y=v[k].breeds[breed];return tr([breed,x.support,x.correct,y.correct,pct(x.recall),pct(y.recall),pct(x.precision),pct(y.precision),pct(x.f1),pct(y.f1),delta(y.f1-x.f1)])}).join('');
}
function matrix(){
 let s=v[$('cm').value], cm=s.confusion_matrix;
 $('matrix').innerHTML='<thead><tr>'+['Actual',...d.breeds,'Miss'].map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+cm.map((row,i)=>'<tr>'+td(d.breeds[i])+row.map((n,j)=>'<td style="background:'+(i===j?'#d5f1e6':n?'#fbe2d5':'#f9faf8')+'">'+(n===0&&j===5?'&ndash;':n)+'</td>').join('')+'</tr>').join('')+'</tbody>';
}
function curve(){
 let full=Math.max(...d.history.map(z=>z.length)),low=Math.floor(Math.min(...d.history.flat())/10)*10;
 let x=i=>38+411*i/(full-1), y=t=>202-171*(t-low)/(90-low);
 let o='<g font-family="system-ui" font-size="11" fill="#536968">';
 for(let i=low;i<=90;i+=10)o+='<path d="M38 '+y(i)+'H449" stroke="#dce3df"/><text x="2" y="'+(y(i)+4)+'">'+i+'%</text>';
 for(let i=0;i<full;i++)if(!i||(i+1)%5===0||i===full-1)o+='<text text-anchor="middle" x="'+x(i)+'" y="222">'+(i+1)+'</text>';
 d.history.forEach((s,j)=>{let c=j?'#007560':'#385ca3', idx=j?d.best-1:s.indexOf(Math.max(...s));
 o+='<polyline fill="none" stroke-width="2.5" stroke="'+c+'" points="'+s.map((p,i)=>x(i)+','+y(p)).join(' ')+'"/>';
 s.forEach((p,i)=>{o+='<circle cx="'+x(i)+'" cy="'+y(p)+'" r="'+(i===idx?5:2.5)+'" fill="'+c+'"><title>Epoch '+(i+1)+' · '+p.toFixed(2)+'%</title></circle>'});
 o+='<text x="'+x(idx)+'" y="'+(y(s[idx])-12)+'" font-weight="700" text-anchor="middle" fill="'+c+'">'+s[idx].toFixed(2)+'%</text>';
 });
 $('trend').innerHTML=o+'</g>';
}
$('method').onchange=renderBreeds;$('cm').onchange=matrix;renderBreeds();matrix();curve();
d.breeds.forEach(b=>$('breed').add(new Option(b,b)));
let start=0;
function photos(){
 const k=$('outcome').value,g=$('breed').value,m=$('origin').value;
 const rows=d.rows.filter(r=>(k==='changes'?r.outcome.startsWith('newly'):k==='miss'?r.method==='miss':k==='all'||r.outcome===k)&&(g==='all'||r.breed===g)&&(m==='all'||r.method===m));
 const total=rows.length, last=Math.min(start+10,total);
 $('photosbody').innerHTML=rows.slice(start,last).map(r=>{
 const url=d.source+r.relative_path.split('/').map(encodeURIComponent).join('/');
 const show=x=>'<span class="'+(x===r.breed?'up':'down')+'">'+safe(x)+'</span>';
 return tr([safe(r.split_group),r.breed,show(r.baseline),show(r.approach_b),{rf:'RF-DETR',yolo:'YOLO',miss:'None'}[r.method],r.candidates,'<a target="_blank" rel="noopener" href="'+url+'">Open</a>',r.method==='miss'?'&ndash;':'<a target="_blank" rel="noopener" href="masks/'+r.sha256+'.png">PNG</a>']);
 }).join('');
 $('page').textContent=total?(start+1)+' – '+last+' of '+total:'No matching photos';
 $('prev').disabled=start===0;$('next').disabled=last===total;
}
for(const id of ['breed','origin','outcome'])$(id).onchange=()=>{start=0;photos()};
$('prev').onclick=()=>{start=Math.max(start-10,0);photos()};$('next').onclick=()=>{start+=10;photos()};photos();
</script></body></html>"""

if __name__=='__main__':
    os.umask(0o077)
    build(sys.argv[1])
