"""Reconcile label ownership on the original pixel grid. Preserve the pilot targets."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review import *
from decisions import *
pre=rawzip('prelim.zip')
metrics=json.loads(pre.read('metrics.json'))
f1=rawzip('follow.zip')
f2=rawzip('follow2.zip')
assert len(metrics)==639
for label in ('sam','follow','follow2'):
    m=json.loads(file(V/(label+'.json')))
    assert m['sha']==sha(file(V/(label+'.zip')))
def key(i,j):return f'{i:03d}-{j:02d}'
def fill(m,n):
    b=m.astype('uint8')
    _,l,s,_=cv2.connectedComponentsWithStats(1-b)
    keep=s[:,4]<=n
    keep[0]=False
    for side in [l[0,:],l[-1,:],l[:,0],l[:,-1]]:keep[side]=False
    return m|keep[l]
def clean(m,limit):
    _,l,s,_=cv2.connectedComponentsWithStats(m.astype('uint8'))
    keep=s[:,4]>min(limit,max(1,s[1:,4].max()//3))
    keep[0]=False
    return keep[l]
def closed(m,n=3):
    return cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)))>0
def decision(i,j):
    if i>200 or j in accept.get(i,[]):return 'new instance',j,'Visually identified separate cattle instance.'
    if (i,j) in combine:return 'link to existing',combine[i,j],focus[i]
    return 'exclude',0,omit[i,j]
def correct(r):
    i=r['i']
    base=[int(x['name'][-2:]) for x in r['originals']]
    masks={j:mat(pre,key(i,j)) for j in base}
    assert all(j<20 for j in masks)
    edits=defaultdict(list)
    proposals=[]
    def prior(j):return mat(inputs,key(i,j))
    def first(j):return mat(f1,key(i,j))
    def last(j):return mat(f2,key(i,j))
    def modify(j,m,note):
        assert m.any(),(i,j,note)
        masks[j]=m
        edits[j].append(note)
    def region(x,y,X,Y):
        m=np.zeros_like(masks[1])
        m[y:Y,x:X]=True
        return m
    def poly(*points):
        return cv2.fillPoly(np.zeros_like(masks[1],'uint8'),[np.int32(points)],1)>0
    def limited(m,x,y,X,Y):return m&region(x,y,X,Y)
    def extend(j,m,cap=12):return fill(closed(masks[j]|m),cap)
    for prop in r['proposals']:
        j=int(prop['name'][-2:])
        choice,target,note=decision(i,j)
        proposals.append(dict(photo=i,proposal=key(i,j),source=prop['model'],detector_score=round(prop['score'],5),
                              decision=choice,target=key(i,target) if target else '',note=note))
        if not target:continue
        piece=mat(pre,prop['name'])
        if target==j:masks[j]=piece
        else:
            if i==20:piece=piece&prior(2)
            modify(target,masks[target]|piece,'associate '+key(i,j))
    if i==14:
        modify(22,extend(22,first(31)),'recover lowered head')
    if i==29:
        # The back animal has a horn extending over a third animal.
        horn=limited(masks[21],4,0,133,72)&poly((8,0),(22,0),(125,50),(125,73),(92,67),(35,38))
        if horn.any():
            modify(4,masks[4]|horn,'link horn')
            modify(21,masks[21]&~horn,'exclude crossing horn')
    if i==43:
        legs=first(31)&poly((131,339),(174,339),(198,365),(195,434),(132,434))
        legs|=limited(masks[1],139,353,192,428)
        modify(31,clean(legs,12),'separate visible legs')
    if i==44:
        back=first(31)|first(32)
        # Keep the curved dark tail of the front animal in the brown mask.
        darktail=limited(first(33),28,161,134,329)
        modify(31,fill(closed(back&~darktail),35),'separate white animal')
        modify(1,extend(1,first(33)),'recover foreground tail')
    if i==140:
        m=masks[21].copy()
        m[0:226,360:392]=False
        modify(21,m,'remove fence post')
    if i==158:
        patch=region(584,99,777,220)
        calf=fill(closed(last(31)),16)
        ear=(masks[2]&~calf)&patch
        modify(2,(masks[2]&~patch)|(calf&patch),'exclude adult ear')
        modify(1,masks[1]|ear,'restore adult ear')
    if i in [161,162,163]:
        # One partly hidden calf. The front legs and the two hind legs
        # need separate zooms, with the thin tail retained from the wide view.
        front=first(32)
        rear=first(33)
        tail=limited(first(31),563,223,672,294)
        calf=fill(closed(front|rear|tail),36)
        modify(31,clean(calf,7),'split visible nursing calf from foreground cow')
    if i==189:
        head=fill(closed(last(31)),23)
        modify(1,masks[1]|head,'restore foreground head')
        modify(2,masks[2]&~masks[1],'exclude front ear')
    if i==190:
        modify(21,extend(21,first(31)),'include legs behind white cow')
    if i==197:
        modify(31,fill(last(31),9),'other animal above back')
        dewlap=limited(last(32),401,394,849,700)
        modify(1,fill(closed(masks[1]|dewlap,5),1150),'recover shaded dewlap')
    if i==198:
        modify(3,fill(closed(last(31)),15),'replace divider with border muzzle')
        modify(22,clean(fill(closed(last(32)),52),15),'recover far animal above back')
        dewlap=limited(last(33),202,410,585,807)
        modify(1,fill(closed(masks[1]|dewlap,5),1250),'recover shaded dewlap')
    if i==201:modify(31,clean(last(31),6),'background cattle between two others')
    if i==202:modify(31,clean(fill(closed(first(31)),64),20),'dark cattle behind text and post')
    if i==203:
        modify(31,clean(last(31),2),'far left grazing animal')
        modify(32,clean(last(32),5),'head in top row')
    if i==204:modify(24,clean(extend(24,first(31)|last(32)),12),'recover partially hidden head')
    if i==206:modify(32,clean(last(32),3),'background animal by vehicles')
    if i==209:
        modify(32,clean(last(32),3),'behind handler')
        modify(33,clean(last(33),3),'far shed entrance')
    if i==220:
        modify(31,clean(fill(closed(last(34)|first(31)),8),4),'head and legs at trough')
        modify(32,clean(first(32),6),'animal between two others')
        modify(23,clean(first(33),6),'separate rear animal')
    if i==226:
        modify(31,clean(fill(closed(first(31)),5),3),'right border animal')
        modify(32,clean(first(32),3),'background animal left of people')
    assert set(j for j in masks if j>=31)==set(extra.get(i,[])),i
    # Assign contested pixels once. Where identity is clear, apply explicit
    # foreground priority. Else prefer outline supported by a larger local core.
    forced={43:[31],44:[31],158:[2],161:[31],162:[31],163:[31],189:[1],
            190:[1,2],197:[1,2],198:[1,2],220:[1,21,31,32],234:[1,21]}
    order=forced.get(i,[1] if i>200 else [])
    sizes={j:int(m.sum()) for j,m in masks.items()}
    occupied=np.zeros_like(masks[1])
    for j in order:
        masks[j]&=~occupied
        occupied|=masks[j]
    rest=[j for j in masks if j not in order]
    count=np.zeros_like(occupied,'uint8')
    for j in rest:
        masks[j]&=~occupied
        count+=masks[j]
    shared=count>1
    if shared.any():
        winner=np.zeros_like(count)
        value=np.full_like(count,-1,'float32')
        for j in rest:
            m=masks[j]
            if not (m&shared).any():continue
            support=cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,3)
            if j in base:support+=.75*prior(j)
            better=m&shared&(support>value)
            winner[better]=j
            value[better]=support[better]
        for j in rest:masks[j]&=~shared|(winner==j)
    for j in masks:
        if i>200 and j==1:
            assert np.array_equal(masks[j],prior(1))
            continue
        if int(masks[j].sum())!=sizes[j]:
            edits[j].append('resolve overlap')
        assert masks[j].any(),(i,j,sizes[j])
        masks[j]=clean(masks[j],min(40,max(2,sizes[j]//13000)))
    assert sum(m.astype('uint8') for m in masks.values()).max()==1
    return masks,edits,proposals

def run(dest):
    pack=io.BytesIO()
    notes={}
    proposals=[]
    bands=Counter()
    with zipfile.ZipFile(pack,'w') as z:
        for r in info:
            i=r['i']
            masks,edits,props=correct(r)
            proposals.extend(props)
            for j,m in sorted(masks.items()):
                name=key(i,j)
                size=int(m.sum())
                assert size>=55 and m.shape==(r['h'],r['w']),(name,size)
                write(z,name+'.png',png(m))
                if j<20:
                    before=mat(inputs,name)
                    n_before=int(before.sum())
                    agree=round(iou(before,m),6)
                    changed=int(np.count_nonzero(m^before))
                else:n_before=0;agree=None;changed=size
                reasons=[]
                if size<.003*r['w']*r['h'] or size<700:reasons.append('small')
                if j>=20 and (i<=200 or i in (201,202,203,204,206,207,209,211,220,222,226,234,239)):
                    reasons.append('occlusion or partial view')
                if j<20 and i<=200:
                    z0=metrics[name]
                    if agree<.80 or z0['cross_scale_iou']<.8:reasons.append('substantial outline difference')
                    if i in (43,44,158,161,162,163,189,197,198) and j==1:reasons.append('contact between animals')
                    if name in ('198-03','143-03','144-03','188-03','188-04','119-03','119-04','026-05'):
                        reasons.append('partial view')
                notes[name]=dict(key=name,image_id=i,slot=j,source_area=n_before,pixels=size,
                    changed_pixels=changed,draft_iou=agree,edits=' | '.join(edits.get(j,[])),
                    caution=' | '.join(reasons))
                bands['pilot' if i>200 and r['flagged'] else 'other' if i>200 else 'new',j<20]+=1
    assert len(proposals)==136
    print(bands,'extra candidates',Counter(x['decision'] for x in proposals),flush=True)
    print('large',[(k,x['draft_iou']) for k,x in notes.items() if x['source_area'] and x['draft_iou']<.68],flush=True)
    print('caution',sum(bool(x['caution']) for x in notes.values()),flush=True)
    if dest:
        with zipfile.ZipFile(pack,'a') as z:
            write(z,'notes.json',pretty(notes).encode())
            write(z,'proposals.json',pretty(proposals).encode())
        save(V/(dest+'.zip'),pack.getvalue())
if __name__=='__main__':
    run(sys.argv[1] if len(sys.argv)>1 else None)
