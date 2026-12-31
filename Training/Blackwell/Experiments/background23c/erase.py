"""Cattle exclusion for a secondary whole-scene check. No target pixels used for the fill."""
import numpy as np
from PIL import Image,ImageFilter,ImageDraw
def block(im,mask,additional=()):
    assert mask.size==im.size
    # Exclude a 2% margin, plus any visibly missed animal areas.
    raw=mask.copy()
    pen=ImageDraw.Draw(raw)
    for b in additional:pen.rectangle(b,fill=255)
    import scipy.ndimage as nd
    n=max(2,round(min(im.size)*.02))
    area=nd.maximum_filter(np.asarray(raw),size=2*n+1)>0
    assert area.any() and not area.all()
    small=(min(im.width,320),round(im.height*min(im.width,320)/im.width))
    occluded=Image.fromarray(area.astype('uint8')*255)
    color=np.array(im)
    # Neutralize all animal pixels before any resampling. Use only clear neighbors during filling.
    color[area]=0
    hidden=np.asarray(occluded.resize(small,Image.Resampling.BOX))>0
    hidden=nd.maximum_filter(hidden,3)
    scaled=np.array(Image.fromarray(color).resize(small,Image.Resampling.BILINEAR))
    if hidden.all():raise ValueError('all hidden')
    ind=nd.distance_transform_edt(hidden,return_distances=False,return_indices=True)
    fill=Image.fromarray(scaled[tuple(ind)]).filter(ImageFilter.GaussianBlur(max(4,min(small)*.045))).resize(im.size,Image.Resampling.BILINEAR)
    # Feather outwards only. Excluded pixels never pass through.
    eroded=occluded.filter(ImageFilter.GaussianBlur(max(1,n*.4)))
    fade=Image.fromarray(np.maximum(np.asarray(eroded),np.asarray(occluded)))
    result=Image.composite(fill,Image.fromarray(color),fade)
    return result
