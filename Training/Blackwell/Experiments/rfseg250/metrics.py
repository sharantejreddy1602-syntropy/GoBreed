"""Single-class instance mask metrics. Top 100 detections, greedy matching by confidence."""
import numpy as np
def assignments(record,threshold):
    # Each prediction and each visible individual may be matched only once.
    iou=np.asarray(record['iou'],dtype=np.float64)
    used=np.zeros(iou.shape[1],dtype=bool)
    tp=np.zeros(iou.shape[0],dtype=bool)
    ids=np.full(tp.shape,-1,dtype=int)
    for j,vals in enumerate(iou):
        if used.all():break
        best=int(np.argmax(np.where(used,-1.,vals)))
        if not used[best] and vals[best]>=threshold:
            used[best]=True;tp[j]=True;ids[j]=best
    return tp,ids
def metrics(records):
    scores=np.concatenate([np.asarray(x['scores']) for x in records])
    nt=sum(len(x['cautions']) for x in records)
    sort=np.argsort(-scores,kind='stable')
    aps=[]
    for j in range(10):
        hits=np.concatenate([assignments(q,(50+5*j)/100)[0] for q in records])[sort]
        tp=hits.cumsum()
        recalls=tp/nt
        precisions=tp/np.arange(1,len(tp)+1)
        envelope=np.maximum.accumulate(precisions[::-1])[::-1]
        idx=recalls.searchsorted(np.linspace(0,1,101),side='left')
        aps.append(float(np.r_[envelope,0.][idx].mean()))
    total=perfect=multi=multi_all=primary=0
    high=high_hit=0
    ious=[];images=[]
    for rec in records:
        count=len(rec['cautions'])
        selected=np.array(rec['scores'])>=.5
        n=int(selected.sum())
        hit,ids=assignments(rec,.50)
        pairs=[(j,int(ids[j])) for j in np.flatnonzero(hit&selected)]
        found={k for j,k in pairs}
        matched=len(pairs)
        vals=[float(rec['iou'][j][k]) for j,k in pairs]
        total+=n
        ious+=vals
        primary+=int(0 in found)
        perfect+=int(matched==n==count)
        if count>=2:
            multi+=1;multi_all+=int(matched==count)
        high+=sum(rec['cautions'])
        high_hit+=sum(rec['cautions'][k] for k in found)
        images.append(dict(image_id=rec['image_id'],source_breed=rec['source_breed'],targets=count,
            predicted=n,matches=matched,missed=count-matched,extra=n-matched,
            first_target=int(0 in found),iou_sum=sum(vals),full_coverage=int(matched==count)))
    tp=len(ious)
    return dict(photos=len(records),instances=nt,mask_ap=float(np.mean(aps)),ap50=aps[0],ap75=aps[5],ap_per_threshold=aps,
           tp=tp,fp=total-tp,fn=nt-tp,precision=tp/max(1,total),recall=tp/nt,f1=2*tp/(total+nt),
           iou_matched=sum(ious)/max(1,tp),dice_matched=sum(2*x/(1+x) for x in ious)/max(1,tp),
           iou_per_target=sum(ious)/nt,first_targets_found=primary,perfect_instance_counts_and_matches=perfect,
           multi_photos=multi,all_found_multi=multi_all,caution_total=high,caution_hits=high_hit,
           other_hits=tp-high_hit,other_total=nt-high),images
