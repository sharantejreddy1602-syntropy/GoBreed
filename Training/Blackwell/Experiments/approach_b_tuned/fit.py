"""Approach B. Reuse Experiment 21's exact classifier, optimizer and selection rule."""
from pathlib import Path
import os,sys,fcntl,time,random,math,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mask_io as m
sys.path.insert(0,str(m.BASE))
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_OFFLINE='1',
                  OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
import torch
from torch.utils.data import DataLoader
import experiment21_settings as settings
from gobreed_model import build_model,source
from train_official import now,check,safe,atomic,emit,csv_out,sha,head_id,log_history,save_state,audit_data,HEAD_HASH
from shared_gpu import Watch,check_idle
from safetensors.torch import save as tensor_bytes, load_file
import transformers

class Masked(source.GoBreedDataset):
    def __init__(self,split,out,records):
        check(split in ('train','val'),'forbidden split')
        super().__init__(split)
        self.out=out
        self.items=[records[r['sha256']] for r in self.rows]
        for r,item in zip(self.rows,self.items):
            check(all(r[k]==item[k] for k in ('relative_path','split','sha256','breed','split_group')),'mask mapping')
        self.missing=[i for i,row in enumerate(self.items) if row['method']=='miss']

    def __getitem__(self,index):
        img=m.masked(self.directory,self.rows[index],source.ROTATIONS,self.out,self.items[index],source)
        if img is None:
            # Only to preserve the original shuffle order. Never passed to the classifier.
            return torch.zeros((3,224,224)),self.targets[index],False
        return img,self.targets[index],True

def loaders(cfg,out,records):
    return tuple(DataLoader(Masked(s,out,records),batch_size=cfg['loader']['batch_size'],
                        shuffle=s=='train',num_workers=cfg['loader']['workers'],drop_last=False,
                        generator=torch.Generator().manual_seed(cfg['seed'])) for s in ('train','val'))

def score(target,logits,keep,loss_sum,classes):
    from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
    check(logits.shape==(len(target),5) and logits.isfinite().all().item(),'nonfinite logits')
    guessed=logits.argmax(1)
    guessed[~keep]=5
    truth,pred=target.numpy(),guessed.numpy()
    p,r,f,n=precision_recall_fscore_support(truth,pred,labels=range(5),zero_division=0)
    cm=confusion_matrix(truth,pred,labels=range(6))[:5,:]
    loss=float(loss_sum)/int(keep.sum())
    check(math.isfinite(loss) and (n>0).all() and cm.sum()==len(target),'invalid scores')
    return dict(images=len(target),classified=int(keep.sum()),abstained=int((~keep).sum()),loss=loss,
        correct=int(cm.trace()),accuracy=float(cm.trace()/len(target)),macro_precision=float(p.mean()),
        macro_recall=float(r.mean()),macro_f1=float(f.mean()),confusion_matrix=cm.tolist(),
        breeds={name:dict(precision=float(p[i]),recall=float(r[i]),f1=float(f[i]),support=int(n[i]))
                for i,name in enumerate(classes)})

def epoch_pass(net,loader,mode,criterion,opt,guard,classes):
    training=mode=='train'
    check(loader.dataset.split==mode and mode in ('train','val'),'forbidden split')
    net.train(training)
    check(not net.encoder.training and net.head.training==training,'model mode')
    labels,logits,kept,losses=[],[],[],[]
    t0=time.perf_counter()
    with torch.set_grad_enabled(training):
        for pixels,target,valid in loader:
            guard.check()
            check(valid.any().item(),'no automatic masks in batch')
            if training:
                opt.zero_grad(set_to_none=True)
            scores=net(pixels[valid].cuda())
            loss=criterion(scores,target[valid].cuda())
            if training:
                loss.backward()
                check(torch.isfinite(loss).item() and all(torch.isfinite(p.grad).all().item()
                    for p in net.head.parameters()),'invalid step')
                opt.step()
            dense=torch.zeros((len(target),5),dtype=scores.dtype)
            dense[valid]=scores.detach().cpu()
            labels.append(target)
            logits.append(dense)
            kept.append(valid)
            losses.append(loss.detach()*int(valid.sum()))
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
    return metrics,z

def validation_files(directory,data,z,classes):
    probs=z.softmax(1)
    output=[]
    for i,r in enumerate(data.rows):
        row={k:r[k] for k in ('relative_path','animal_id','split_group','keep_together','breed','sha256')}
        method=data.items[i]['method']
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
    output=m.project(runid)
    weights=safe(m.ROOT/'Checkpoints'/runid)
    check(not weights.exists() and not (output/'start.json').exists(),'fresh run only')
    seg=json.loads((output/'segmentation.json').read_bytes())
    check(seg['rule']==m.RULE and seg['run']==runid and seg['images']==3533 and
          seg['masks_sha256']==sha(output/'masks.csv') and seg['test_images_used']==0,'mask audit')
    check(all(sha(m.HERE/k)==v for k,v in seg['source'].items()),'mask script changed')
    records={row['sha256']:row for row in m.table(output/'masks.csv')}
    check(len(records)==3533 and m.stats(records.values())==seg['counts'],'counts')
    config=settings.load_config()
    config.update(experiment='Approach B',name='Automatic whole-animal masks with fine-tuned RF-DETR',baseline_run=m.REF)
    config['data'].update(segmentation=True,mask_policy=m.RULE,mask_index_sha256=seg['masks_sha256'],
                          missed={s:v.get('miss',0) for s,v in seg['counts'].items()},
                          metrics='All assigned photos, misses count as false negatives. Loss on available masks.')
    classes=config['data']['classes']
    seed=config['seed']
    random.seed(seed)
    torch.manual_seed(seed)
    limit=config['schedule']['max_epochs']
    check_idle()
    print(now(),'Verifying masks, split assignments, weights and head seed',flush=True)
    train,val=loaders(config,output,records)
    audit_data(train,val)
    net=build_model(encoder_dtype=torch.bfloat16,seed=seed)
    check(head_id(net.head)==HEAD_HASH,'Wrong initial head')
    net.info['masking']=m.RULE
    weights.mkdir(mode=0o700)
    emit(output/'settings.json',config)
    CFG_HASH=sha(output/'settings.json')
    emit(output/'start.json',dict(run=runid,started_utc=now(),model=net.info,
        settings_sha256=CFG_HASH,head_start_sha256=HEAD_HASH,torch=str(torch.__version__),
        transformers=transformers.__version__,cuda_runtime=torch.version.cuda,
        code={s:sha(m.HERE/s) for s in ('fit.py','segment.py','mask_io.py','launch.py')},
        reused_code=m.INTEGRITY,test_images_used=0,loader_workers=2,live_image_loading=True,process_cap=0.25))
    history=[]
    selection=settings.Selection(config)
    with Watch() as guard:
        check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'Expected one BF16 GPU')
        torch.cuda.set_per_process_memory_fraction(.25,0)
        guard.check(poll=True)
        net=net.cuda()
        loss_fn,opt,sched=settings.make_components(net,config)
        versions=[p._version for p in net.encoder.parameters()]
        start_epoch=1
        print(now(),runid,guard.start['name'],'training',seg['counts'],flush=True)
        for epoch in range(start_epoch,limit+1):
            guard.check(poll=True)
            torch.cuda.reset_peak_memory_stats()
            lr=opt.param_groups[0]["lr"]
            tr,_=epoch_pass(net,train,"train",loss_fn,opt,guard,classes)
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
                  f"best {selection.best_epoch} patience {patience}/7",flush=True)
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
        record=dict(run=runid,status="PASS",completed_utc=now(),epochs=len(history),updates=92*len(history),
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
