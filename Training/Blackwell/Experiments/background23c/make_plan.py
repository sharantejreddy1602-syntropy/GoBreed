"""Pre-commit all scene IDs and rectangles before reading classifier outputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from backgrounds import *
from erase import block
selection=[[2,4,5,6],[0,1,5,7],[0,1,2,6],[0,3,7,9],[0,1,2,3]]
external={'broxburn':(0,0,1,1),'newyork':(.17,.05,.99,.99),'village':(0,0,1,1),'alabama':(.335,.23,.955,.96)}

def make():
    assert len(TR)==2928 and len(V)==605
    # Supplemental area covers missed fragments from overlapping cattle in one crowded scene.
    more={350:[(0,0,799,506)],427:[(1760,409,1919,675)],428:[(1768,210,1919,494)]}
    patches=js(folder/'patch_candidates.json')
    patches={t['key']:t for t in patches}
    assert len(patches)==599
    for key,row in patches.items():
        i=row['i']
        assert V[i]['sha256']==key
        row['more']=more.get(i,[])
        if i==350:row['box']=[0,519,96,591]
        if i in [427,428]:
            x,y,X,Y=row['box']
            row['box']=[x,y,x+512,y+384]
        x,y,X,Y=row['box']
        with Image.open(exc/(key+'.png')) as im:
            assert not im.crop(row['box']).getbbox() and im.width>=X>x>=0 and im.height>=Y>y>=0
        assert (X-x)*3==(Y-y)*4
    official={r['sha256'] for r in m.table(split/'manifest.csv')}
    donors=[]
    for b,ids in zip(Dclasses,selection):
        a=candidates(b)
        for i in ids:
            it=a[i];key=it['sha256']
            r=TR[key]
            assert r['split']=='train' and r['breed']==b
            p=out/'masks'/it['file']
            assert m.sha(p)==it['mask_sha256']
            with Image.open(p) as mask:box,n=bestbox(np.asarray(mask))
            donors.append(dict(id='D%02d'%len(donors),breed=b,group=r['split_group'],relative_path=r['relative_path'],key=key,box=box,pad=n))
    assert len({f['group'] for f in donors})==len(donors)==20
    outside=[]
    for name,box in external.items():
        p=folder/'backdrops'/(name+'.jpg')
        info=js(p.with_suffix('.json'))
        assert m.sha(p)==info['sha256'] and info['sha256'] not in official
        with Image.open(p) as src:
            im=ImageOps.exif_transpose(src).convert('RGB')
        roi=tuple(round(t*n) for t,n in zip(box,im.size*2))
        im=ImageOps.fit(im.crop(roi),(960,720),method=Image.Resampling.LANCZOS)
        buffer=io.BytesIO()
        im.save(buffer,format='PNG',compress_level=3)
        once(folder/'external'/(name+'.png'),buffer.getvalue())
        outside.append(dict(**info,roi=roi,prepared_sha256=sha(buffer.getvalue())))
    plan=dict(matched=599,run='experiment23c-s42-20261228T133317Z',comparison='fixed 23.c classifier, validation only',
              donors=donors,external=outside,patches=patches,exclusion_sha=m.sha(exc/'checked.json'),
              primary=['original','neutral','patch','cross','external'],controls=['same','erased','wide_cross','wide_same'])
    once(folder/'plan.json',json.dumps(plan,indent=1).encode())
    print('Frozen',m.sha(folder/'plan.json'),len(patches),len(donors),len(outside))
if __name__=='__main__':make()
