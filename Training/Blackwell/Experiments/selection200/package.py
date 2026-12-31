"""Package the draft masks, interactive offline review and source files into one portable ZIP."""
from pathlib import Path
import sys,os,io,json,hashlib,csv,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from assemble import HERE,DEST,RUN,rows,read,digest,put,save,pretty
def build():
    photos=rows(DEST/'photos.csv')
    masks=rows(DEST/'masks.csv')
    coco=json.loads(read(DEST/'annotations/instances.json'))
    assert len(photos)==len(coco['images'])==200 and len(masks)==len(coco['annotations'])==503
    records=[]
    for x,y in zip(photos,coco['images']):
        i=int(x['image_id'])
        assert i==y['id'] and x['file']=='images/'+y['file_name']
        assert digest(read(DEST/x['file']))==x['sha256']
        r=dict(i=i,b=x['source_breed'],g=x['split_group'],f=x['file'],w=y['width'],h=y['height'],
               m=x['mask_model'],a=[])
        for z in masks:
            if int(z['image_id'])!=i:continue
            ann=coco['annotations'][int(z['annotation_id'])-1]
            assert digest(read(DEST/z['file']))==z['sha256']
            assert ann['image_id']==i and ann['category_id']==1 and ann['iscrowd']==0
            r['a'].append(dict(f=z['file'],c=ann['segmentation']['counts'],area=ann['area']))
        assert 2<=len(r['a'])==int(x['instances'])<=5
        records.append(r)
    html=read(HERE/'viewer.html').decode('utf8')
    assert html.count('__RECORDS__')==1
    page=html.replace('__RECORDS__',json.dumps(records,separators=(',',':')).replace('<','\\u003c'))
    save('index.html',page)
    save('README.md',read(HERE/'README_multi.md'))
    paths=[x['file'] for x in photos+masks]+['photos.csv','masks.csv','README.md','index.html','audit.json',
                                               'annotations/instances.json']
    assert len(paths)==len(set(paths))==709
    sums={k:digest(read(DEST/k)) for k in sorted(paths)}
    save('SHA256SUMS.txt',''.join(h+'  '+k+'\n' for k,h in sums.items()))
    paths.append('SHA256SUMS.txt')
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_STORED) as z:
        for k in sorted(paths):
            entry=zipfile.ZipInfo(DEST.name+'/'+k,(2026,12,29,0,0,0))
            entry.create_system=3
            entry.external_attr=0o100644<<16
            z.writestr(entry,read(DEST/k))
    name=DEST.name+'.zip'
    put(name,output.getvalue())
    with zipfile.ZipFile(RUN/name) as z:
        assert len(z.namelist())==710 and z.testzip() is None
        assert all(digest(z.read(DEST.name+'/'+k))==h for k,h in sums.items())
    h=digest(read(RUN/name))
    put(name+'.sha256',h+'  '+name+'\n')
    print('PASS',len(paths),'files',len(output.getvalue()),'bytes',h,flush=True)
if __name__=='__main__':
    os.umask(0o077)
    assert not sys.flags.optimize
    build()
