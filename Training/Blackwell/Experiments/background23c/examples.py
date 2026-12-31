"""Build display previews from the already evaluated inputs. Never use thumbnails as classifier inputs."""
import base64,json,sys,io
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from backgrounds import *
from erase import block
def tile(im):
    w,h=[max(1,(224*x+max(im.size)//2)//max(im.size)) for x in im.size]
    pane=Image.new('RGB',(224,224),(124,116,104))
    pane.paste(im.resize((w,h),Image.Resampling.BICUBIC),((224-w)//2,(224-h)//2))
    data=io.BytesIO()
    pane.save(data,format='JPEG',quality=86)
    return 'data:image/jpeg;base64,'+base64.b64encode(data.getvalue()).decode()
def make():
    cfg=js(folder/'plan.json')
    s=js(folder/'summary.json')
    assert js(folder/'verification.json')['status']=='PASS'
    S={r['relative_path']:r for r in V}
    names=s['classes']
    with np.load(folder/'responses.npz',allow_pickle=False) as arrays:
        p=arrays['p']
        lookup={k:i for i,k in enumerate(arrays['keys'])}
        views=arrays['view'].tolist()
    photos=m.table(folder/'paired_photos.csv')
    pool={}
    donor_labels={}
    for r in cfg['donors']:
        source=frame(TR[r['key']])
        name='patch_'+r['id']
        pool[name]=source.crop(r['box'])
        donor_labels[name]=r['group']
    for r in cfg['external']:
        with Image.open(folder/'external'/(r['id']+'.png')) as im:pool['external_'+r['id']]=im.copy()
    selected=[]
    for c in names:
        subset=sorted([r for r in photos if r['breed']==c],key=lambda v:(int(v['cross_changed']),v['sha256']))
        for rank in [.1,.5,.9]:
            row=subset[round((len(subset)-1)*rank)]
            r=S[row['relative_path']];k=r['sha256']
            assert k==row['sha256'] and r['split']=='val'
            im=frame(r)
            with Image.open(out/'masks'/M[k]['file']) as img:mask=img.copy()
            with Image.open(exc/(k+'.png')) as img:union=img.copy()
            patch=cfg['patches'][k]
            assert mask.size==im.size and not union.crop(patch['box']).getbbox()
            scenes={'original':im,'neutral':m.composite(im,mask),'patch':im.crop(patch['box']),'erased':block(im,union,patch['more'])}
            for name,background in pool.items():
                res=ImageOps.fit(background,im.size,method=Image.Resampling.BICUBIC)
                new=Image.composite(im,res,mask)
                assert not np.any((np.asarray(im)!=np.asarray(new))[np.asarray(mask)>0])
                scenes[name]=new
            images={}
            for name,scene in scenes.items():
                z=p[lookup[k],views.index(name)]
                images[name]=dict(img=tile(scene),winner=names[z.argmax()],top=float(z.max()),score=float(z[names.index(c)]))
            assert len(images)==28 and images['original']['winner']==row['original']
            selected.append(dict(breed=c,photo=P(row['relative_path']).name,group=row['split_group'],src=row['relative_path'],
                                 rank=int(100*rank),changes=int(row['cross_changed']),views=images))
    assert len({r['src'] for r in selected})==15
    doc=dict(photos=selected,donor_labels=donor_labels,donor_breed={'patch_'+v['id']:v['breed'] for v in cfg['donors']},
        external={'external_'+v['id']:v['credit'] for v in cfg['external']})
    once(folder/'example_inputs.json',json.dumps(doc,ensure_ascii=True,separators=(',',':')).encode())
    print('Verified',len(selected),'matched examples and',len(selected)*28,'input previews',m.sha(folder/'example_inputs.json')[:14])
if __name__=='__main__':make()
