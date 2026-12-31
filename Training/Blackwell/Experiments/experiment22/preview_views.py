"""Verify real train tensors and make a standalone, lossless comparison page."""
from pathlib import Path
import base64, hashlib, io, json, sys
from html import escape
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import augmented_pipeline as a
from augmented_pipeline import torch, np, Image, base

PICKS = (60,1251,1925,2219,2653,427,2292,2336,2328,2858)
def label(params):
    if params is None:
        return "Reference crop-free resize"
    parts=[]
    if params["flip"]:parts.append("Flip")
    for key,fmt in [("degrees","{:+.1f}\u00b0"),("brightness","Light {:+.1%}"),("contrast","Contrast {:+.1%}"),("zoom_factor","Size {:.1%}")]:
        value=params[key]
        if key=="degrees" and value!=0:parts.append(fmt.format(value))
        if key in ("brightness","contrast") and value!=1:parts.append(fmt.format(value-1))
        if key=="zoom_factor" and value!=1:parts.append(fmt.format(value))
    if params["dx"] or params["dy"]:
        parts.append("Shift {:+d}, {:+d} px".format(params["dx"],params["dy"]))
    return " \u00b7 ".join(parts) or "No change"

def preview(dest):
    torch.set_num_threads(1)
    ds=a.TrainingViews()
    ref=base.GoBreedDataset("train")
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GoBreed | Experiment 22 photo check</title>
<style>
*{box-sizing:border-box}body{margin:0;padding:20px;background:#f2f5ef;color:#153c31;font:16px/1.5 system-ui}
main{max-width:990px;margin:auto}h1{font-size:clamp(28px,4vw,42px);letter-spacing:-.04em;margin:4px 0 8px;line-height:1.15}
header{padding:20px 0 16px}header b{letter-spacing:.09em;font-size:13px;color:#17684e}p{margin:8px 0}
article{background:white;border-radius:15px;margin-bottom:16px;padding:18px;border:1px solid #d9e5de;break-inside:avoid}
h2{font-size:19px;margin:0 0 11px;display:flex;justify-content:space-between;gap:10px;align-items:baseline;flex-wrap:wrap}
small{font-weight:450;color:#43645a;font-size:13px;overflow-wrap:anywhere}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0;min-width:0}
img{width:100%;display:block;border-radius:7px;margin:5px 0}figcaption{font-size:13px;color:#435b53}
figure b{font-size:14px;color:#0a705c}button{cursor:pointer;background:white;border:1px solid #b2c6bd;border-radius:6px;padding:7px 13px;margin:4px 5px 4px 0;color:#154736}
button[aria-pressed=true]{color:white;background:#115842}nav{padding:6px 0}
@media(max-width:600px){body{padding:9px}.grid{gap:6px}article{padding:9px}figure b,figcaption{font-size:11px}}
</style><main><header><b>GOBREED &nbsp; / &nbsp; EXPERIMENT 22</b><h1>What the classifier sees</h1>
<p>Ten training photos across five breeds. Each row shows the same source photo after standard preprocessing and after two seeded augmentation draws. The examples include portrait, square, rotated and landscape inputs.</p>
<p>These previews reverse normalization on the actual 224 \u00d7 224 loader outputs. Gray borders represent neutral padding. All images are from the training split.</p></header><nav>"""
    for b in ("All",*base.CLASSES):
        page+=f'<button aria-pressed="{str(b=="All").lower()}">{b}</button>'
    page+="</nav>"
    check=[]
    for i in PICKS:
        r=ds.rows[i]
        page+=f'<article data-breed="{r["breed"]}"><h2>{r["animal_id"]}<small>{escape(Path(r["relative_path"]).name)} &nbsp; / &nbsp; {r["collection"]}</small></h2><div class="grid">'
        hashes=[]
        for epoch in range(3):
            if epoch:
                ds.set_epoch(epoch)
                tensor,cls,v=ds.inspect(i)
            else:
                tensor,cls=ref[i]
                v=None
            assert cls==ds.targets[i] and torch.isfinite(tensor).all()
            data=tensor.numpy()
            hs=hashlib.sha256(data.astype("<f4",copy=False)).hexdigest()
            if epoch==0:assert hs==ds.records[i]["tensor_sha256"]
            hashes.append(hs)
            rgb=np.rint(255*np.clip(data*a.STD+a.MEAN,0,1)).astype("uint8").transpose(1,2,0)
            buf=io.BytesIO()
            Image.fromarray(rgb).save(buf,format="PNG")
            content=base64.b64encode(buf.getvalue()).decode("ascii")
            title=f"Epoch {epoch}" if epoch else "Reference"
            page+=f'<figure><b>{title}</b><img alt="{r["animal_id"]} {title}" src="data:image/png;base64,{content}"><figcaption>{label(v)}</figcaption></figure>'
        page+='</div></article>'
        check.append(dict(index=i,source_sha256=r["sha256"],label=r["breed"],tensor_hashes=hashes))
    page+="""<script>const buttons=[...document.querySelectorAll('button')];
buttons.forEach(b=>b.onclick=()=>{buttons.forEach(z=>z.setAttribute('aria-pressed',String(z===b)));
document.querySelectorAll('article').forEach(row=>row.hidden=b.textContent!=='All'&&b.textContent!==row.dataset.breed);});</script></main></html>"""
    dest.mkdir(exist_ok=True,parents=True)
    for name,data in [("previews.html",page),("preview-hashes.json",json.dumps(check,indent=2))]:
        p=dest/name
        if not p.exists():
            with p.open('xb') as f:f.write(data.encode("utf8"))
        assert p.read_bytes()==data.encode("utf8")
    print('Checked 10 real photos across five breeds, 30 input tensors.',flush=True)

if __name__=="__main__":
    preview(Path(sys.argv[1]))
