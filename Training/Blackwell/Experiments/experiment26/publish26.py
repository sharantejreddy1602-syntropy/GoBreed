"""Offline, self-contained pilot report. Run after audit26 has verified the evidence."""
import json
import math
import statistics as st
import sys
from html import escape
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit26 import OUT, REF, HERE, RATES, CLASSES, read, rows, audit

STYLE = """
:root{color-scheme:light dark;--ink:light-dark(#16362e,#e2f0e8);--dim:light-dark(#52655c,#b2c8bd);--rule:light-dark(#ccd9d2,#40534e);--page:light-dark(#fcfbf7,#12211e);--tint:light-dark(#e3f1e9,#1d3d34);--c0:light-dark(#66716f,#b6c3be);--c1:light-dark(#2865ac,#89c1ff);--c2:light-dark(#08715b,#66dcb8);--c3:light-dark(#ad440d,#ffaf72)}
*{box-sizing:border-box}body{margin:auto;max-width:1090px;padding:26px clamp(15px,4vw,55px) 55px;background:var(--page);color:var(--ink);font:16px/1.53 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header{border-top:5px solid var(--ink);padding-top:14px}.kicker{font-size:.78rem;font-weight:700;letter-spacing:.13em;text-transform:uppercase}
h1,h2{font:normal clamp(32px,4.6vw,54px)/1.09 Georgia,serif;letter-spacing:-.02em;margin:14px 0}
h2{font-size:clamp(24px,3.4vw,32px)}p{margin:9px 0;max-width:88ch}.lead{font-size:1.1rem}
section,footer{border-top:1px solid var(--rule);margin-top:28px;padding-top:10px}a,summary{color:var(--c2);text-underline-offset:.19em}
nav{display:flex;gap:6px 22px;flex-wrap:wrap;margin:14px 0}summary{font-weight:600;padding:8px 0;cursor:pointer}
.muted,small,footer{color:var(--dim);font-size:.9rem}table{border-collapse:collapse;width:100%;font-size:.95rem;margin:14px 0}
td,th{padding:9px 10px;text-align:right;border-bottom:1px solid var(--rule)}th:first-child,td:first-child{text-align:left}
thead th{font-size:.83rem;font-weight:600;color:var(--dim)}.chosen{background:var(--tint);font-weight:650}.scroll{overflow-x:auto}
figure{margin:0}.legend{display:flex;align-items:center;flex-wrap:wrap;gap:5px 22px;font-size:.9rem;margin:12px 0}.legend span{white-space:nowrap}
.legend b{font-size:1.2em;margin-right:5px}.chart{display:block;width:100%;height:auto;max-height:388px;color:var(--ink)}
.chart text{font:14px system-ui,sans-serif;fill:currentColor}.chart .tick{fill:var(--dim)}.mobile{display:none}.desktop{display:block}
fieldset{border:0;margin:0;padding:5px 0}label{display:inline-flex;align-items:center;gap:5px;margin-right:16px;padding:8px 1px}
input{width:17px;height:17px;accent-color:var(--c2)}#accuracy{display:none}fieldset:has(#acc:checked) #accuracy{display:block}fieldset:has(#acc:checked) #macro{display:none}
@media(max-width:660px){.mobile{display:block}.desktop{display:none}.chart text{font-size:13px}table{font-size:.88rem}td,th{padding:8px 6px}body{font-size:15px}input{margin:0}label{min-height:44px}}
@media print{body{padding:0;max-width:none}section,figure{break-inside:avoid}a{color:inherit}nav,fieldset label{display:none}details{break-inside:avoid}:root{color-scheme:light}}
"""


def pct(x):
    return f"{x:.2%}"


def label(k):
    return "Frozen 24.a" if k == 0 else f"{k:.6f}"


def series():
    return {k:read((OUT/f"lr-{k:g}" if k else REF)/"epochs.json")[:10] for k in [0]+RATES}


def curve(data, metric, chosen, compact=False):
    width = 360 if compact else 910
    height = 290 if compact else 325
    left, right, top, base = 47, width-18, 36, height-38
    values = [[100*r["val"][metric] for r in history] for history in data.values()]
    low = math.floor(min(map(min, values))/5)*5
    high = math.ceil(max(map(max, values))/5)*5
    gap = (right-left)/9
    def x(e):
        return left + gap*(e-1)
    def y(v):
        return base - (v-low)*(base-top)/(high-low)
    caption = "Validation " + ("Macro F1" if metric=="macro_f1" else "accuracy")
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{caption} by epoch" class="chart" viewBox="0 0 {width} {height}">',
             f'<title>{caption} across the first ten epochs. The table below gives exact values.</title>',
             f'<rect x="{x(7.5)}" y="{top-10}" width="{right-x(7.5)+7}" height="{base-top+10}" fill="var(--tint)"/>',
             f'<text x="{right}" text-anchor="end" y="17">{"Selection" if compact else "Selection window"}</text>']
    step = 5 if high-low <= 35 else 10
    for tick in range(low,high+1,step):
        parts += [f'<path stroke="var(--rule)" d="M{left},{y(tick)}H{right}"/>',
                  f'<text class="tick" x="{left-9}" y="{y(tick)+5}" text-anchor="end">{tick}%</text>']
    for epoch in range(1,11):
        parts.append(f'<text class="tick" x="{x(epoch)}" y="{base+24}" text-anchor="middle">{epoch}</text>')
    for i in sorted(range(4), key=lambda j: list(data)[j]==chosen):
        k = list(data)[i]
        coords = [(x(j),y(v)) for j,v in enumerate(values[i],1)]
        path = " ".join(f"{a:.3f},{b:.3f}" for a,b in coords)
        stroke = f"var(--c{i})"
        sw = 3.1 if k==chosen else 1.9
        dash = ' stroke-dasharray="6 5"' if i==0 else ""
        parts.append(f'<g fill="{stroke}"><polyline stroke="{stroke}" stroke-width="{sw}" fill="none" points="{path}"{dash}/>')
        for e,(a,b) in enumerate(coords,1):
            tip = f"{label(k)} / epoch {e} / {values[i][e-1]:.2f}%"
            symbol = [f'<path d="M-4,0H4" stroke="{stroke}" stroke-width="2.5"/>',
                      '<circle r="3.2"/>','<rect x="-3" y="-3" width="6" height="6"/>',
                      '<path d="M0,-4L4,3H-4Z"/>'][i]
            parts.append(f'<g transform="translate({a:.3f},{b:.3f})"><title>{tip}</title>{symbol}</g>')
        parts.append("</g>")
    return "".join(parts)+"</svg>"


def table(headers, body, selected=None):
    h = "".join(f'<th scope="col">{s}</th>' for s in headers)
    content = []
    for i,row in enumerate(body):
        style = ' class="chosen"' if i == selected else ""
        content.append(f'<tr{style}><th scope="row">{row[0]}</th>'+"".join(f"<td>{x}</td>" for x in row[1:])+"</tr>")
    return f'<div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{"".join(content)}</tbody></table></div>'


def report(proof):
    bench = read(OUT/"benchmark.json")
    loaded = series()
    selected = proof["selected_backbone_lr"]
    metrics = [read(OUT/"finished.json")["baseline_first_ten"]] + read(OUT/"finished.json")["trials"]
    best = next(m for m in metrics if m["backbone_lr"]==selected)
    difference = 100*(best["mean_macro_f1"]-metrics[0]["mean_macro_f1"])
    direction = "above" if difference>0 else "below" if difference<0 else "level with"
    legend = "".join(f'<span><b style="color:var(--c{i})">{symbol}</b>{label(k)}</span>'
                     for i,(k,symbol) in enumerate(zip(loaded, ["—","●","■","▲"])))
    curves = ""
    for n,key in (("macro","macro_f1"),("accuracy","accuracy")):
        curves += (f'<div id="{n}"><div class="desktop">{curve(loaded,key,selected)}</div>'
                   f'<div class="mobile">{curve(loaded,key,selected,True)}</div></div>')
    scores = table(["Backbone rate","Mean Macro F1","Mean accuracy","Mean loss","Best F1","Best epoch"],
                   [[label(r["backbone_lr"]) + (" · selected" if r==best else ""),pct(r["mean_macro_f1"]),
                     pct(r["mean_accuracy"]),f'{r["mean_val_loss"]:.4f}',pct(r["best_macro_f1"]),r["best_epoch"]]
                    for r in metrics],list(loaded).index(selected))
    epoch_table = table(["Epoch"]+[label(k) for k in loaded],
                        [[i+1]+[pct(v[i]["val"]["macro_f1"]) for v in loaded.values()] for i in range(10)])
    breed_rows = [[b]+[pct(st.mean(h["val"]["breeds"][b]["f1"] for h in data[-3:]))
                        for data in loaded.values()] for b in CLASSES]
    breeds = table(["Breed"]+[label(k) for k in loaded], breed_rows)
    speed = table(["Training mode","Peak allocated","Peak reserved","ms per step","Images/s"],[
        [name, f'{b["peak_allocated_MiB"]/1024:.2f} GiB',f'{b["peak_reserved_MiB"]/1024:.2f} GiB',
         f'{b["mean_ms"]:.2f}',f'{b["images_per_second"]:,.0f}']
        for name,b in [("Frozen 24.a",bench["frozen"]),("Partial 26",bench["partial"])]])
    history = [r for k,v in loaded.items() if k for r in v]
    training = [r["train"]["seconds"] for r in history]
    validation = [r["val"]["seconds"] for r in history]
    real_speed = sum(r["train"]["classified"] for r in history) / sum(training)
    peak = max(h["peak_mib"] for h in history)/1024
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>GoBreed · Experiment 26 learning rates</title><style>{STYLE}</style></head><body>
<header><div class="kicker">GoBreed &nbsp; / &nbsp; Experiment 26 &nbsp; / &nbsp; Validation pilot</div>
<h1>Choosing a learning rate for DINOv2</h1>
<p class="lead">Start the last two transformer blocks and final normalization layer at <strong>{label(selected)}</strong>.
Keep the classifier at <strong>0.001</strong>. The selected rate averaged <strong>{pct(best["mean_macro_f1"])}</strong> validation Macro F1 over epochs 8–10,
{abs(difference):.2f} percentage points {direction} the frozen reference in the same window.</p>
<p class="muted">Three 10-epoch trials · Seed 42 · 605 validation images · 631 test images held out</p>
<nav><a href="selected.json">Selected settings</a><a href="history.csv">Epoch data</a>
<a href="weights.csv">Weight audit</a><a href="audit.json">Verification</a></nav></header>
<section><h2>Validation scores by epoch</h2>
<figure><figcaption>Each line follows one starting rate. The shaded interval covers the three epochs used to choose the rate.</figcaption>
<fieldset><legend class="muted">Metric</legend>
<label><input type="radio" id="f1" name="measure" checked>Macro F1</label>
<label><input type="radio" id="acc" name="measure">Accuracy</label>
<div class="legend">{legend}</div>{curves}</fieldset></figure>
{scores}
<p class="muted">Means use epochs 8–10. Best F1 uses one epoch from the first ten for each run. The 24.a reference used the same images, order, masks and augmentation draws. Its full run reached 85.07% at epoch 13.</p>
<details><summary>Macro F1 for all ten epochs</summary>{epoch_table}</details>
<details><summary>Mean F1 by breed over epochs 8–10</summary>{breeds}</details></section>
<section><h2>Blackwell training speed</h2>
<p>{escape(bench["gpu"]["name"])} · Batch size 32 · 224 × 224 pixels</p>
{speed}
<p class="muted">Six warm-up steps followed by 30 synchronized steps on the same training batch already on the GPU. Each step included prediction, weighted loss, backward propagation, safety checks and AdamW. PyTorch reports the allocated and reserved peaks separately. Neither includes all CUDA driver overhead.</p>
<p>With loading, mask compositing and augmentation included, training averaged <strong>{real_speed:.1f} usable images/s</strong>.
A full pass took {st.mean(training):.2f} s for training and {st.mean(validation):.2f} s for validation, on average.
Peak allocated memory in the trials was {peak:.2f} GiB.</p></section>
<section><h2>Which weights changed?</h2>
<p>The first optimizer step updated 40 tensors with 25,203,717 parameters. All 402 frozen tensors, containing 279,174,144 parameters, kept identical hashes across the step and each completed trial.</p>
{table(["Component","Tensors changed","Parameters trained"],[["Transformer block 23 (index 22)",18,"12,598,272"],["Transformer block 24 (index 23)",18,"12,598,272"],["Final LayerNorm",2,"2,048"],["Classifier",2,"5,125"],["Embeddings and first 22 blocks",0,0]])}
<p>All three trials started from the same DINOv2 Large with Registers weights and fresh seed-42 classifier. The initial outputs matched the frozen model exactly on the benchmark batch. The encoder used BF16 computation with FP32 trainable weights and optimizer moments. Restoring each trial’s best weights reproduced all validation logits exactly.</p></section>
<section><h2>How to interpret this pilot</h2>
<p>Each epoch used 2,919 automatically segmented full-frame training photos in 92 updates. Nine records had no usable mask. Six missing validation masks counted as errors in the 605-image evaluation. Validation loss covers the 599 classified images.</p>
<p>Each breed contributes equally to Macro F1. The selection rule takes the highest three-epoch mean, then lower mean validation loss, then the smaller initial rate. All trials used the first ten epochs of the same 30-epoch cosine schedule. Both rates decay to 1% of their starting values at epoch 30.</p>
<p>This single-seed screen selects settings for a fresh training run. It cannot establish generalization to new farms. The official run and held-out test evaluation remain pending.</p></section>
<footer><nav><a href="protocol.json">Trial protocol</a><a href="benchmark.json">GPU timings</a><a href="comparison.csv">Rate comparison</a>
<a href="updates.json">Update checks</a><a href="run.log">Training log</a></nav>
GoBreed · 30 December 2026 UTC · The independent audit recomputed the scores for all 18,150 validation predictions.</footer></body></html>"""


def artifacts():
    proof = audit()
    return {"audit.json": json.dumps(proof, indent=2)+"\n", "report.html": report(proof)}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for name, text in artifacts().items():
        path = OUT / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(text.encode("utf-8"))
        assert path.read_bytes() == text.encode("utf-8")
        print(name, "verified")
