"""Experiment 25. Match 24.a with a 10% mask crop before the original transforms."""
from pathlib import Path
import sys,os,json,math,random,time,fcntl,hashlib,warnings
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1',
                  OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import data25 as v25
from data25 import HERE,KEYS,m,settings,old as v24
sys.path.insert(0,str(m.BASE))
import torch
from gobreed_model import build_model,source
from train_official import now,check,safe,atomic,emit,csv_out,sha,head_id,log_history,HEAD_HASH
from shared_gpu import Watch,check_idle
from safetensors.torch import save as tensor_bytes,load_file
import transformers
warnings.filterwarnings('ignore',message='The default value of .*average.*',category=FutureWarning)

def score(target,logits,keep,loss_sum,classes):
    from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
    check(logits.shape==(len(target),5) and logits.isfinite().all().item(),'nonfinite logits')
    guessed=logits.argmax(1)
    guessed[~keep]=5
    truth,pred=target.numpy(),guessed.numpy()
    p,r,f,n=precision_recall_fscore_support(truth,pred,labels=range(5),average=None,zero_division=0)
    cm=confusion_matrix(truth,pred,labels=range(6))[:5,:]
    loss=float(loss_sum)/int(keep.sum())
    check(math.isfinite(loss) and (n>0).all() and cm.sum()==len(target),'invalid scores')
    return dict(images=len(target),classified=int(keep.sum()),abstained=int((~keep).sum()),loss=loss,
        correct=int(cm.trace()),accuracy=float(cm.trace()/len(target)),macro_precision=float(p.mean()),
        macro_recall=float(r.mean()),macro_f1=float(f.mean()),confusion_matrix=cm.tolist(),
        breeds={name:dict(precision=float(p[i]),recall=float(r[i]),f1=float(f[i]),support=int(n[i]))
                for i,name in enumerate(classes)})

def epoch_pass(net,loader,mode,criterion,opt,guard,classes,objective=None):
    training=mode=='train'
    check(loader.dataset.split==mode and mode in ('train','val'),'forbidden split')
    net.train(training)
    check(not net.encoder.training and net.head.training==training,'model mode')
    labels,logits,kept,losses=[],[],[],[]
    ids,views,draws,masses,weighted=[],[],[],[],[]
    t0=time.perf_counter()
    with torch.set_grad_enabled(training):
        for pixels,target,valid,index,which,flags in loader:
            ids.append(index)
            views.append(which)
            draws.append(flags)
            guard.check()
            check(valid.any().item(),'no automatic masks in batch')
            if training:
                opt.zero_grad(set_to_none=True)
            scores=net(pixels[valid].cuda())
            truth=target[valid].cuda()
            plain=criterion(scores.detach(),truth)
            if training:
                loss=objective(scores,truth)
                loss.backward()
                mass=objective.weight[truth].sum().double()
                masses.append(mass)
                weighted.append(loss.detach().double()*mass)
                check(torch.isfinite(loss).item() and all(torch.isfinite(p.grad).all().item()
                    for p in net.head.parameters()),'invalid step')
                opt.step()
            dense=torch.zeros((len(target),5),dtype=scores.dtype)
            dense[valid]=scores.detach().cpu()
            labels.append(target)
            logits.append(dense)
            kept.append(valid)
            losses.append(plain*int(valid.sum()))
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-t0
    guard.check(poll=True)
    y,z,ok=torch.cat(labels),torch.cat(logits),torch.cat(kept)
    check(len(y)==len(loader.dataset) and len(labels)==len(loader) and
          int((~ok).sum())==len(loader.dataset.missing),'batch coverage')
    if training:
        check(len(loader)==92 and len(labels[-1])==16,'training batch count')
    else:
        check(len(loader)==19 and len(labels[-1])==29,'validation batch count')
        check(torch.equal(y,torch.tensor(loader.dataset.targets)) and
              torch.where(~ok)[0].tolist()==loader.dataset.missing,'validation order changed')
    metrics=score(y,z,ok,torch.stack(losses).double().sum(),classes)
    metrics.update(batches=len(labels),last_batch=len(labels[-1]),seconds=round(elapsed,4),
                   images_per_s=round(int(ok.sum())/elapsed,3))
    indices,view,draw=torch.cat(ids),torch.cat(views),torch.cat(draws)
    check(torch.equal(indices.sort().values,torch.arange(len(y))) and
          torch.equal(y,torch.tensor(loader.dataset.targets)[indices]),'one pass without duplicates')
    ordered=indices.argsort()
    masks=view[ordered]
    valid=ok[ordered]
    flag=draw[ordered]
    methods=[loader.dataset.method(i) for i in range(len(y))]
    check(torch.equal(masks,torch.tensor([int(x in ('rf','yolo')) for x in methods])) and
          torch.equal(valid,torch.tensor([x!='miss' for x in methods])),'actual input checks')
    metrics.update(masked=int(masks.sum()),original=methods.count('original'),
                   order_sha256=hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
                   view_sha256=hashlib.sha256(bytes((masks+2*(~valid)).tolist())).hexdigest())
    if training:
        metrics['weighted_loss']=float(torch.stack(weighted).sum()/torch.stack(masses).sum())
        metrics['augmented']=int((flag!=0).sum())
        metrics['operations']={k:int(((flag&(1<<j))!=0).sum()) for j,k in enumerate(KEYS)}
        metrics['draw_sha256']=hashlib.sha256(bytes(flag.tolist())).hexdigest()
        check(math.isfinite(metrics['weighted_loss']) and all(metrics['operations'].values()),'training transformations')
    else:
        check(not draw.any() and torch.equal(indices,torch.arange(605)),'validation transformations')
    return metrics,z

def validation_files(directory,data,z,classes):
    probs=z.softmax(1)
    output=[]
    for i,r in enumerate(data.rows):
        row={k:r[k] for k in ('relative_path','animal_id','split_group','keep_together','breed','sha256')}
        method=data.method(i)
        predicted=classes[int(z[i].argmax())] if method!='miss' else 'abstain'
        row.update(method=method,prediction=predicted,correct=int(predicted==r['breed']))
        for j,name in enumerate(classes):
            row['prob_'+name]=float(probs[i,j]) if method!='miss' else ''
        output.append(row)
    csv_out(directory/'validation_predictions.csv',output)
    groups=[]
    for g in sorted({r['split_group'] for r in output}):
        block=[r for r in output if r['split_group']==g]
        label=block[0]['breed']
        check(all(r['breed']==label for r in block),'mixed group')
        n=sum(r['correct'] for r in block)
        groups.append(dict(split_group=g,breed=label,images=len(block),correct=n,accuracy=n/len(block),
                      **{('pred_'+k):sum(r['prediction']==k for r in block) for k in classes+['abstain']}))
    csv_out(directory/'validation_groups.csv',groups)
    return len(groups)

import io
def save_state(file, payload):
    buf=io.BytesIO()
    torch.save(payload,buf)
    atomic(file,buf.getvalue())


def read_state(path, tag):
    s=torch.load(safe(path),map_location="cpu",weights_only=True)
    check(s["run"]==tag and s["settings_sha256"]==CFG_HASH, "Checkpoint mismatch")
    return s



def execute(runid):
    global CFG_HASH
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    check_idle()
    print(now(),runid,'Checking masks, training configuration and validation inputs',flush=True)
    config,train,val,records,crops,precheck=v25.setup(runid)
    output=safe(m.ROOT/'Results'/runid)
    weights=safe(m.ROOT/'Checkpoints'/runid)
    check(not weights.exists() and not output.exists(),'fresh run required')
    output.mkdir(mode=0o700)
    csv_out(output/'crop_index.csv',crops)
    precheck['index_sha256']=sha(output/'crop_index.csv')
    emit(output/'preflight.json',precheck)
    classes=config['data']['classes']
    seed=config['seed']
    random.seed(seed)
    torch.manual_seed(seed)
    limit=config['schedule']['max_epochs']
    check_idle()
    print(now(),'Input checks passed',train.dataset.mode,val.dataset.mode,flush=True)
    net=build_model(encoder_dtype=torch.bfloat16,seed=seed)
    check(head_id(net.head)==HEAD_HASH,'Wrong initial head')
    net.info['view_policy']=config['data']
    weights.mkdir(mode=0o700)
    emit(output/'settings.json',config)
    CFG_HASH=sha(output/'settings.json')
    emit(output/'start.json',dict(run=runid,started_utc=now(),model=net.info,
        settings_sha256=CFG_HASH,head_start_sha256=HEAD_HASH,torch=str(torch.__version__),
        transformers=transformers.__version__,cuda_runtime=torch.version.cuda,
        code={s:sha(HERE/s) for s in ('train25.py','data25.py','crop25.py')},
        dependencies={str(p.relative_to(m.ROOT)):h for p,h in v25.CODE.items()},
        reused_code=m.INTEGRITY,test_images_used=0,loader_workers=2,live_image_loading=True,process_cap=0.25))
    history=[]
    selection=settings.Selection(config)
    with Watch() as guard:
        check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'Expected one BF16 GPU')
        torch.cuda.set_per_process_memory_fraction(.25,0)
        guard.check(poll=True)
        net=net.cuda()
        loss_fn,opt,sched=settings.make_components(net,settings.load_config())
        objective=torch.nn.CrossEntropyLoss(weight=torch.tensor(config['loss']['class_weights'],device='cuda',dtype=torch.float32))
        check(loss_fn.weight is None and objective.weight is not None and config['loss']['label_smoothing']==0,'loss scope')
        demo=torch.arange(40,device='cuda',dtype=torch.float32).reshape(8,5).sin()
        indices=torch.tensor([0,1,1,2,3,4,3,1],device='cuda')
        w=objective.weight[indices]
        torch.testing.assert_close(objective(demo,indices),-(w*demo.log_softmax(1)[torch.arange(8),indices]).sum()/w.sum())
        versions=[p._version for p in net.encoder.parameters()]
        start_epoch=1
        print(now(),runid,guard.start['name'],'training',config['experiment'],config['weighting']['method'],flush=True)
        for epoch in range(start_epoch,limit+1):
            guard.check(poll=True)
            torch.cuda.reset_peak_memory_stats()
            lr=opt.param_groups[0]["lr"]
            train.dataset.epoch=epoch
            tr,_=epoch_pass(net,train,"train",loss_fn,opt,guard,classes,objective)
            va,_=epoch_pass(net,val,"val",loss_fn,opt,guard,classes)
            check(versions==[p._version for p in net.encoder.parameters()]
                  and all(p.grad is None for p in net.encoder.parameters()), "Encoder updated")
            check(all(int(opt.state[p]["step"].item())==92*epoch for p in net.head.parameters()),
                  "Wrong update count")
            save,stop=selection.update(epoch,va["macro_f1"],va["loss"])
            patience=epoch-selection.improved_at
            history.append(dict(epoch=epoch,lr=lr,train=tr,val=va,updates=92*epoch,
                improved=save,best_epoch=selection.best_epoch,patience=patience,stop=stop,
                completed_utc=now(),peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1)))
            if epoch<limit and not stop:
                sched.step()
            state=dict(run=runid,epoch=epoch,history=history,head=net.head.state_dict(),
                head_sha256=head_id(net.head),model=net.info,settings_sha256=CFG_HASH,config=config,
                optimizer=opt.state_dict(),scheduler=sched.state_dict(),selection=selection.__dict__.copy(),
                train_rng=train.generator.get_state(),val_rng=val.generator.get_state(),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate())
            if save:
                save_state(weights/"best.pt",state)
            save_state(weights/"last.pt",state)
            log_history(output,history,classes)
            print(f"{now()} epoch {epoch:02d} lr {lr:.8f} train_loss {tr['loss']:.5f} val_loss {va['loss']:.5f} "
                  f"val_acc {va['accuracy']:.5f} macro_F1 {va['macro_f1']:.6f} Ongole {va['breeds']['Ongole']['recall']:.4f} "
                  f"best {selection.best_epoch} patience {patience}/7 masked {tr['masked']} original {tr['original']}",flush=True)
            if stop:
                print("EARLY STOP",epoch,flush=True)
                break
        check(history and (history[-1]["stop"] or len(history)==limit), "Incomplete run")
        guard.check(poll=True)
        best=read_state(weights/"best.pt",runid)
        last=read_state(weights/"last.pt",runid)
        check(last["epoch"]==len(history) and best["epoch"]==selection.best_epoch, "Checkpoint epoch mismatch")
        net.head.load_state_dict(best["head"],strict=True)
        check(head_id(net.head)==best["head_sha256"]!=HEAD_HASH,"Wrong restored parameters")
        meta=dict(encoder=net.info["repo"], revision=net.info["revision"], run=runid, epoch=str(best["epoch"]),
                  classes=json.dumps(classes), feature="CLS", settings_sha256=CFG_HASH, source=net.info["sha256"]["model.safetensors"])
        atomic(weights/"best_head.safetensors",tensor_bytes({k:v.detach().cpu().contiguous()
               for k,v in net.head.state_dict().items()}, metadata=meta))
        net.head.load_state_dict(load_file(weights/"best_head.safetensors",device="cpu"),strict=True)
        check(head_id(net.head)==best["head_sha256"], "Exported head differs")
        verified,z=epoch_pass(net,val,"val",loss_fn,opt,guard,classes)
        ref=history[best["epoch"]-1]["val"]
        check(verified["confusion_matrix"]==ref["confusion_matrix"] and abs(verified["loss"]-ref["loss"])<1e-5,
              "Replayed results differ")
        groups=validation_files(output,val.dataset,z,classes)
        check(groups==69, "Validation group count differs")
        csv_out(output/"confusion_matrix.csv",[dict(actual=name,**dict(zip(classes+["abstain"],row)))
                for name,row in zip(classes,verified["confusion_matrix"])])
        guard.check(poll=True)
        # Secondary evaluation after checkpoint selection. Never used for model development.
        other=v24.loader('val',records,config['data']['alternate_evaluation'])
        extra,ez=epoch_pass(net,other,"val",loss_fn,opt,guard,classes)
        alt=safe(output/'alternate')
        alt.mkdir(mode=0o700)
        check(validation_files(alt,other.dataset,ez,classes)==69,'secondary groups')
        emit(alt/'metrics.json',extra)
        guard.check(poll=True)
        # Evaluate the selected classifier on 24.a's uncropped masks, without gradients or reselection.
        uncropped=v24.loader('val',records,'masked')
        unc,uz=epoch_pass(net,uncropped,'val',loss_fn,opt,guard,classes)
        uncdir=safe(output/'uncropped')
        uncdir.mkdir(mode=0o700)
        check(validation_files(uncdir,uncropped.dataset,uz,classes)==69,'uncropped groups')
        emit(uncdir/'metrics.json',unc)
        guard.check(poll=True)
        record=dict(run=runid,uncropped_validation=unc,crop_index_sha256=precheck['index_sha256'],alternate_validation=extra,primary_view=val.dataset.mode,alternate_view=other.dataset.mode,status="PASS",completed_utc=now(),epochs=len(history),updates=92*len(history),
                    reason="early_stopping" if history[-1]["stop"] else "maximum_epochs",best_epoch=best["epoch"],
                    last_improvement=selection.improved_at,patience=history[-1]["patience"],best_validation=verified,
                    validation_groups=groups,test_images_used=0,best_replayed=True,backbone_frozen=True,
                    best_head_sha256=best["head_sha256"],initial_head_sha256=HEAD_HASH,
                    peak_step_allocated_mib=max(r["peak_mib"] for r in history),
                    checkpoints={f:sha(weights/f) for f in ("best.pt","last.pt","best_head.safetensors")},
                    monitor_samples=guard.samples,initial_gpu=guard.start,competing_job_detected=False)
        emit(output/"verified.json",record)
        print("VERIFIED",now(),runid,"best",best["epoch"],"at",verified["macro_f1"],"accuracy",verified["accuracy"],
              "epochs",len(history),record["reason"],flush=True)



if __name__=='__main__':
    os.umask(0o077)
    os.nice(10)
    with safe(m.ROOT/'.tmp/experiment21-benchmark.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(sys.argv[1])
