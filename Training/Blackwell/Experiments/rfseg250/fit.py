"""RF-DETR Seg 2XL, training-only internal validation for GoBreed."""
from runtime import *
from metrics import metrics
import torch,numpy as np
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from importlib.metadata import version
def csvout(path,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    put(path,buf.getvalue())
def checkpoint(net,epoch,ap):
    p=secure(C/f'epoch-{epoch:02d}.safetensors')
    assert not p.exists()
    state={k:v.detach().cpu().contiguous().clone() for k,v in net.state_dict().items()}
    assert all(torch.isfinite(v).all() for v in state.values())
    save_file(state,str(p),metadata=dict(architecture='RFDETRSeg2XLarge',rfdetr=version('rfdetr'),
        resolution='768',labels='0 cattle',num_classes='1',group_detr='13',seed='42',
        epoch=str(epoch),validation_mask_ap=str(ap),input_sha256=sha(Z),pretrained_sha256=sha(W)))
    return p
@torch.inference_mode()
def matrices(pred,gt):
    # Compare on the model input grid. Accumulate intersections exactly on binary values.
    a=(F.interpolate(pred[:,None].float(),size=gt.shape[-2:],mode='bilinear',
                      align_corners=False)[:,0]>0).flatten(1).float()
    b=gt.flatten(1).float()
    inter=a@b.T
    denominator=a.sum(1)[:,None]+b.sum(1)[None,:]-inter
    return inter/denominator.clamp(min=1)
@torch.inference_mode()
def predict(net,entries,row,guard):
    net.eval()
    records=[]
    for start in range(0,len(entries),4):
        guard.check()
        chunk=entries[start:start+4]
        out=net(batch(chunk)[0])
        scores,idx=out['pred_logits'][:,:,row].sigmoid().topk(100,dim=1,sorted=True)
        for j,sample in enumerate(chunk):
            ids=idx[j]
            pred=out['pred_masks'][j].index_select(0,ids)
            iou=matrices(pred,sample['masks'])
            records.append(dict(image_id=sample['i'],source_breed=sample['breed'],cautions=sample['cautions'],
                         scores=scores[j].cpu().tolist(),iou=iou.cpu().tolist()))
        del out
    return records
def f_sched(step,total):
    warm=50
    if step<warm:return .1+.9*(step+1)/warm
    return .1+.9*(1+math.cos(math.pi*(step-warm)/(total-warm-1)))/2
def checkpoint_detail(path):
    return dict(model=path.name,sha256=sha(path),bytes=path.stat().st_size)
def fit(guard):
    assert not any(C.iterdir()) and not (O/'config.json').exists()
    start=now()
    print(start,'verifying dataset and preparing image tensors',flush=True)
    pool=data(guard)
    tr=pool['train'];va=pool['validation']
    assert len(tr)==200 and len(va)==50 and len(tr)%B==0
    assert sum(len(r['boxes']) for r in tr)==548 and sum(len(r['boxes']) for r in va)==137
    net,mc=make()
    print(now(),'evaluating original COCO model',flush=True)
    base_rec=predict(net,va,21,guard)
    baseline,baseline_rows=metrics(base_rec)
    print(now(),'pretrained',json.dumps({k:round(baseline[k],5) for k in ['mask_ap','ap50','precision','recall','f1','tp','fp','fn']}),flush=True)
    assert baseline['tp']>0 and baseline['instances']==137
    crit,opt=adapt(net,mc)
    trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)
    conf=dict(start=start,tag=TAG,seed=SEED,gpu=guard.start,
             architecture='RFDETRSeg2XLarge',size=S,num_classes=1,cattle_index=0,source_index=21,
             group_detr=mc.group_detr,pretrained_sha=sha(W),dataset_sha=sha(Z),folds_sha=sha(E/'folds.csv'),
             original_train_photos=250,original_validation_used=0,original_test_used=0,train_photos=200,
             internal_validation_photos=50,train_instances=548,internal_validation_instances=137,
             batch_size=B,steps_per_epoch=200//B,max_epochs=EPOCHS,patience=PATIENCE,
             selection='highest 768-grid single-class mask AP50:95, 101 recall levels, 100 detections',
             min_delta_for_patience=.001,optimizer='AdamW',frozen='backbone.0.encoder',
             trainable_parameters=trainable,total_parameters=sum(p.numel() for p in net.parameters()),
             learning_rates=dict(segmentation_and_class=3e-5,projector=5e-6,other_unfrozen=1e-5),
             warmup_steps=50,lr_schedule='linear 10% to 100%, then cosine to 10%',weight_decay=.0001,
             gradient_clip=.1,precision='bfloat16 autocast forward, FP32 criterion and evaluation with TF32 allowed',
             loss='RF-DETR SetCriterion including mask CE and Dice, classification, L1 and GIoU, all layers',
             assignment='SciPy linear_sum_assignment in process',training_horizontal_flip=.5,
             photometric_probability=.6,brightness=[.88,1.12],contrast=[.9,1.1],saturation=[.9,1.1],
             resize='768 square, bilinear RGB, nearest-exact binary mask',mask_logit_threshold=0.,
             operating_scores=.5,operating_mask_iou=.5,review_labels='AI reviewed, all 146 cautions retained',
             versions={k:version(k) for k in ['rfdetr','scipy','numpy','torch','torchvision','safetensors']},
             code_sha={p.name:sha(p) for p in E.glob('*.py')})
    savej(O/'config.json',conf)
    savej(O/'pretrained.json',baseline)
    csvout(O/'pretrained_images.csv',baseline_rows)
    put(O/'folds.csv',(E/'folds.csv').read_bytes())
    best=-1.;anchor=-1.;stale=0;step_no=0;epochs=[]
    init_head=net.class_embed.weight.detach().clone()
    best_epoch=0
    duration=time.monotonic()
    hist=secure(O/'history.jsonl')
    for epoch in range(1,EPOCHS+1):
        tic=time.monotonic()
        order=tr[:];random.shuffle(order)
        losses=[]
        for k in range(0,len(order),B):
            guard.check()
            fac=f_sched(step_no,len(tr)//B*EPOCHS)
            losses.append(step(net,crit,opt,order[k:k+B],fac))
            step_no+=1
            if step_no in (1,10):print(now(),'step',step_no,'loss',round(losses[-1][0],5),flush=True)
        assert np.isfinite(losses).all() and not torch.equal(net.class_embed.weight,init_head)
        current=predict(net,va,0,guard)
        stats,per_photo=metrics(current)
        ap=stats['mask_ap']
        assert np.isfinite(ap)
        if ap>anchor+.001:anchor=ap;stale=0
        else:stale+=1
        new_best=ap>best
        if new_best:
            best=ap;best_epoch=epoch
            best_p=checkpoint(net,epoch,ap)
            best_stats=stats
            best_rows=per_photo
            best_records=current
        means=np.mean(losses,axis=0).tolist()
        row=dict(epoch=epoch,updates=step_no,train_loss=means[0],mask_ce=means[1],mask_dice_loss=means[2],
             grad_norm=means[3],head_lr=3e-5*fac,**{k:v for k,v in stats.items() if k!='ap_per_threshold'},
             best_epoch=best_epoch,stale=stale,seconds=round(time.monotonic()-tic,3))
        epochs.append(row)
        with hist.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(now(),'epoch',epoch,'loss %.4f AP %.5f AP50 %.5f P %.4f R %.4f'%(means[0],ap,stats['ap50'],stats['precision'],stats['recall']),
             'best',best_epoch,'patience',stale,'seconds',row['seconds'],flush=True)
        if stale>=PATIENCE:break
    duration=time.monotonic()-duration
    guard.check(poll=True)
    target=secure(C/'best.safetensors')
    os.link(best_p,target)
    result=net.load_state_dict(load_file(str(target),device='cpu'),strict=True)
    verify_records=predict(net,va,0,guard)
    reloaded,_=metrics(verify_records)
    assert abs(reloaded['mask_ap']-best)<1e-7 and reloaded['tp']==best_stats['tp']
    savej(O/'selected.json',best_stats)
    csvout(O/'selected_images.csv',best_rows)
    csvout(O/'epochs.csv',epochs)
    put(O/'matches.json',json.dumps(dict(pretrained=base_rec,selected=best_records),separators=(',',':'),allow_nan=False))
    report=dict(tag=TAG,start=start,finished=now(),epochs=len(epochs),updates=step_no,
             best_epoch=best_epoch,early_stopped=stale>=PATIENCE,training_validation_seconds=duration,
             peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20),samples=guard.samples,
             checkpoint=checkpoint_detail(target),pretrained=baseline,selected=best_stats,strict_reload=True,
             ap_after_reload=reloaded['mask_ap'],original_manifest_sha=sha(R/'Dataset/Working Split/manifest.csv'))
    assert report['original_manifest_sha']=='42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4'
    savej(O/'summary.json',report)
    print(now(),'verified',target,'epoch',best_epoch,'mask AP',best,flush=True)
