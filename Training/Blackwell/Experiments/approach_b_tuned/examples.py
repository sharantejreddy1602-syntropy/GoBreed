"""Local validation diagnostics for low agreement and missing masks. No training inputs changed."""
import base64,sys,io,json
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mask_io as m
from mask_audit import paths,save

def preview(im):
    small=im.copy()
    small.thumbnail((412,288),Image.Resampling.LANCZOS)
    buf=io.BytesIO()
    small.save(buf,format='JPEG',quality=83)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()

def run(tag):
    old,new=paths(tag)
    split=m.ROOT.parents[1]/'Working Split'
    if not (split/'manifest.csv').is_file():
        split=m.SPLIT
    src={r['sha256']:r for r in m.table(split/'manifest.csv') if r['split']=='val'}
    a,b=[{r['sha256']:r for r in m.table(f/'masks.csv') if r['split']=='val'} for f in [old,new]]
    cases={}
    for p in m.table(new/'mask_pairs.csv'):
        if p['split']!='val' or (p['agreement'] and float(p['agreement'])>=.5):
            continue
        h=p['sha256']
        rgb=m.open_photo(split,src[h],{h:int(b[h]['clockwise'])})
        frames=[preview(rgb)]
        for folders,items in [(old,a),(new,b)]:
            r=items[h]
            if r['method']=='miss':
                frames.append(None)
            else:
                path=folders/'masks'/r['file']
                assert m.sha(path)==r['mask_sha256']
                with Image.open(path) as mask:
                    frames.append(preview(m.composite(rgb,mask)))
        cases[h]=frames
    save(new/'examples.json',cases)
    print('Preview cases',len(cases))
if __name__=='__main__':
    run(sys.argv[1])
