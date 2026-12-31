"""Geometry for the selected whole-animal mask. Right and bottom coordinates are exclusive."""
import hashlib,io
from PIL import Image
BG=(124,116,104)
RULE=dict(margin_per_side=0.10,rounding='nearest whole pixel, halves up',
          box='smallest rectangle containing every positive pixel of the oriented selected mask',
          outside_image='pad with the same neutral background',fill_rgb=list(BG),
          sequence='mask, padded crop at native resolution, training transformations only, aspect fit and pad at 224')
def check(ok,reason):
    if not ok:raise ValueError(reason)
def read_mask(directory,item):
    path=directory/item['file']
    check(path.parent==directory and item['file']==item['sha256']+'.png' and path.resolve()==path,'mask path')
    blob=path.read_bytes()
    check(hashlib.sha256(blob).hexdigest()==item['mask_sha256'],'mask checksum')
    with Image.open(io.BytesIO(blob)) as im:
        check(im.mode=='L' and im.size==(int(item['width']),int(item['height'])),'mask mode or geometry')
        return im.copy()
def geometry(mask):
    box=mask.getbbox()
    check(box is not None,'empty mask')
    x,y,X,Y=box
    w,h=X-x,Y-y
    mx,my=(w+5)//10,(h+5)//10
    W,H=w+2*mx,h+2*my
    biggest=max(W,H)
    rw,rh=[max(1,(224*v+biggest//2)//biggest) for v in (W,H)]
    return dict(left=x,top=y,right=X,bottom=Y,margin_x=mx,margin_y=my,width=W,height=H,
                resized_width=rw,resized_height=rh,needs_padding=int(x<mx or y<my or X+mx>mask.width or Y+my>mask.height),
                scale_vs_full=max(mask.size)/biggest)
def crop(rgb,mask,g):
    check(rgb.mode=='RGB' and rgb.size==mask.size,'photo and mask alignment')
    box=tuple(g[k] for k in ('left','top','right','bottom'))
    check(box==mask.getbbox(),'mask bounds changed')
    # Only pixels under the selected mask survive. All four margins are neutral, even at image edges.
    target=Image.new('RGB',(g['width'],g['height']),BG)
    target.paste(rgb.crop(box),(g['margin_x'],g['margin_y']),mask.crop(box))
    return target
def verify(rgb,mask,item):
    hist=mask.histogram()
    check(hist[255]==int(item['pixels'])>0 and sum(hist[1:255])==0,'binary mask')
    g=geometry(mask)
    x,y,X,Y=[g[k] for k in ('left','top','right','bottom')]
    mx,my=g['margin_x'],g['margin_y']
    check((mx,my)==(int((X-x)/10+0.5),int((Y-y)/10+0.5)),'margin rounding')
    # Compare to an independent, full-frame masked composite, then pad and extract.
    composite=Image.composite(rgb,Image.new('RGB',rgb.size,BG),mask)
    reference=Image.new('RGB',(g['width'],g['height']),BG)
    reference.paste(composite,(mx-x,my-y))
    actual=crop(rgb,mask,g)
    check(reference.tobytes()==actual.tobytes(),'pixel mismatch')
    new=Image.new('L',actual.size,0)
    new.paste(mask,(mx-x,my-y))
    check(new.histogram()[255]==hist[255] and new.getbbox()==(mx,my,actual.width-mx,actual.height-my),'mask lost pixels')
    return g,actual
