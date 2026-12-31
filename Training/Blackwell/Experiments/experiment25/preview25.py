"""Display selected training inputs from the actual 10% crop routine without changing the split."""
import base64,json,io,sys,statistics as st,html
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crop25 as cg
from audit25 import HERE,ROOT,SEG,train,train_masks,names,table,js,sha,SPLIT,m

def image(photo,model=True):
    # These are display thumbnails before normalization, with the same 224-pixel fit.
    if model:
        longest=max(photo.size)
        w,h=[max(1,(224*n+longest//2)//longest) for n in photo.size]
        frame=cg.Image.new('RGB',(224,224),cg.BG)
        frame.paste(photo.resize((w,h),cg.Image.Resampling.BICUBIC),((224-w)//2,(224-h)//2))
    else:
        frame=photo.copy()
        frame.thumbnail((360,300))
    buf=io.BytesIO()
    frame.save(buf,format='JPEG',quality=91)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()

def generate():
    rows=table(HERE/'geometry_check.csv')
    lookup={r['sha256']:r for r in train}
    panels=[]
    for breed in names:
        candidates=sorted([v for v in rows if v['split']=='train' and v['breed']==breed],key=lambda v:float(v['scale_vs_full']))
        sample=[candidates[round((len(candidates)-1)*p)] for p in (.5,.9,.1)]
        if breed=='Hallikar':
            sample.insert(0,next(r for r in candidates if r['relative_path'].endswith('Hallik (394).jpg')))
        for r in sample:
            h=r['sha256']
            src=lookup[h]
            item=train_masks[h]
            rgb=m.open_photo(SPLIT,src,{h:int(item['clockwise'])})
            mask=cg.read_mask(SEG/'masks',item)
            g,crop=cg.verify(rgb,mask,item)
            assert all(str(v)==r[k] for k,v in g.items())
            assert src['split']=='train'
            panels.append(dict(name=src['animal_id']+' / '+Path(r['relative_path']).name,breed=breed,
                src=image(rgb,False),full=image(m.composite(rgb,mask)),cropped=image(crop),g=g,orig=list(rgb.size)))
    document=(HERE/'preview_template.html').read_text('utf8')
    text=document.replace('__PANELS__',json.dumps(panels,separators=(',',':'),ensure_ascii=True).replace('<',r'\u003c'))
    p=HERE/'crop_examples.html'
    assert p.resolve()==p and len(panels)==16
    if not p.exists():
        with p.open('xb') as f:f.write(text.encode('utf8'))
    assert p.read_bytes()==text.encode('utf8')
    print('Verified training examples',len(panels),p.stat().st_size)
if __name__=='__main__':generate()
