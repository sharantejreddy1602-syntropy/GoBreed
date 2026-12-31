"""GoBreed 22 trainer with online training views. Invoked from the isolated Blackwell project."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
CFG_HASH = "07d071ed90c390e7680c0d68299c76a8c893662530834ad54f834249913ba261"
HEAD_HASH = "2c896a1ec88bb0a3259a492474ecc21baae64a03bcb3524336f46b354f392e85"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def safe(p):
    check(p.is_relative_to(ROOT) and ".." not in p.parts and p.resolve() == p and not p.is_symlink(), str(p))
    return p


def atomic(path, data):
    safe(path)
    tmp = safe(path.with_name("." + path.name + "." + str(time.time_ns())))
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def emit(path, obj):
    atomic(path, (json.dumps(obj, indent=2, allow_nan=False)+"\n").encode())


def csv_out(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,buf.getvalue().encode("utf8"))


def sha(p):
    return hashlib.sha256(safe(p).read_bytes()).hexdigest()


def head_id(head):
    return hashlib.sha256(b"".join(p.detach().cpu().contiguous().numpy().tobytes()
                                  for p in head.parameters())).hexdigest()


def score(labels, logits, losses, classes):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    tgt, z = torch.cat(labels).cpu(), torch.cat(logits).float().cpu()
    check(z.shape == (len(tgt),5) and z.isfinite().all().item(), "Invalid model outputs")
    pred = z.argmax(1)
    actual, guesses = tgt.numpy(), pred.numpy()
    p,r,f,n = precision_recall_fscore_support(actual, guesses, labels=range(5), average=None, zero_division=0)
    cm = confusion_matrix(actual, guesses, labels=range(5))
    loss = float(torch.stack(losses).double().sum()/len(tgt))
    check(math.isfinite(loss) and (n>0).all(), "Invalid metrics")
    metrics = dict(images=len(tgt), batches=len(labels), last_batch=len(labels[-1]),
        loss=loss, correct=int(cm.trace()), accuracy=float(cm.trace()/len(tgt)), macro_precision=float(p.mean()),
        macro_recall=float(r.mean()), macro_f1=float(f.mean()), confusion_matrix=cm.tolist(),
        breeds={name:dict(precision=float(p[i]),recall=float(r[i]),f1=float(f[i]),support=int(n[i]))
                for i,name in enumerate(classes)})
    return metrics, z


def epoch_pass(net, loader, mode, criterion, opt, guard, classes):
    training = mode=="train"
    check(loader.dataset.split == mode and mode in ("train","val"), "Forbidden split")
    net.train(training)
    check(not net.encoder.training and net.head.training==training, "Frozen model mode changed")
    labels, logits, losses = [], [], []
    t0 = time.perf_counter()
    with torch.set_grad_enabled(training):
        for pixels, target in loader:
            guard.check()
            if training:
                opt.zero_grad(set_to_none=True)
            scores = net(pixels.cuda())
            loss = criterion(scores, target.cuda())
            if training:
                loss.backward()
                check(torch.isfinite(loss).item() and all(torch.isfinite(p.grad).all().item()
                      for p in net.head.parameters()), "Invalid training step")
                opt.step()
            labels.append(target)
            logits.append(scores.detach())
            losses.append(loss.detach()*len(target))
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-t0
    guard.check(poll=True)
    metrics, z = score(labels,logits,losses,classes)
    check(metrics["images"]==len(loader.dataset) and metrics["batches"]==len(loader), "Incomplete pass")
    if training:
        check(len(loader)==92 and metrics["last_batch"]==16, "Training batch coverage")
    else:
        check(len(loader)==19 and metrics["last_batch"]==29, "Validation batch coverage")
        check(torch.equal(torch.cat(labels), torch.tensor(loader.dataset.targets)), "Validation order changed")
    metrics["seconds"]=round(elapsed,4)
    metrics["images_per_s"]=round(len(loader.dataset)/elapsed,3)
    return metrics, z


def log_history(directory, history, classes):
    rows=[]
    for h in history:
        r={k:h[k] for k in ("epoch","lr","updates","best_epoch","patience","improved","stop","peak_mib")}
        for split in ("train","val"):
            for k in ("loss","accuracy","macro_f1","macro_precision","macro_recall","seconds","images_per_s"):
                r[split+"_"+k]=h[split][k]
            for name in classes:
                for met in ("precision","recall","f1"):
                    r[split+"_"+name+"_"+met]=h[split]["breeds"][name][met]
        rows.append(r)
    csv_out(directory/"history.csv",rows)
    emit(directory/"epochs.json",history)


def audit_data(train, val):
    check(train.num_workers==val.num_workers==2 and train.batch_size==val.batch_size==32,
          "Incorrect loader configuration")
    check(len(train.dataset)==2928 and len(val.dataset)==605 and not train.drop_last and not val.drop_last,
          "Unexpected split")
    for key in ("animal_id","split_group","keep_together","sha256","pixel_sha256","canonical_sha256"):
        a,b=({r[key] for r in dl.dataset.rows if r[key]} for dl in (train,val))
        check(a.isdisjoint(b), "Cross-split overlap: "+key)
    for dl in (train,val):
        rows=dl.dataset.rows
        check(all(r["split"]==dl.dataset.split for r in rows) and len(rows)==len({r["sha256"] for r in rows}),
              "Invalid loader membership")
    check([len({r["split_group"] for r in d.dataset.rows}) for d in (train,val)]==[265,69],"Split groups")


def save_state(file, payload):
    buf=io.BytesIO()
    torch.save(payload,buf)
    atomic(file,buf.getvalue())


def read_state(path, tag):
    s=torch.load(safe(path),map_location="cpu",weights_only=True)
    check(s["run"]==tag and s["settings_sha256"]==CFG_HASH, "Checkpoint mismatch")
    return s


def validation_files(directory, data, z, classes):
    probs=z.softmax(1)
    output=[]
    for i,r in enumerate(data.rows):
        predicted=int(z[i].argmax())
        row={k:r[k] for k in ("relative_path","animal_id","split_group","keep_together","breed")}
        row.update(prediction=classes[predicted], correct=int(predicted==data.targets[i]))
        for j,name in enumerate(classes):
            row["prob_"+name]=float(probs[i,j])
        output.append(row)
    csv_out(directory/"validation_predictions.csv",output)
    bygroup=[]
    for group in sorted(set(r["split_group"] for r in output)):
        block=[r for r in output if r["split_group"]==group]
        label=block[0]["breed"]
        check(all(r["breed"]==label for r in block), "Mixed group")
        n=sum(r["correct"] for r in block)
        bygroup.append(dict(split_group=group,breed=label,images=len(block),correct=n,accuracy=n/len(block),
                        **{("pred_"+k):sum(r["prediction"]==k for r in block) for k in classes}))
    csv_out(directory/"validation_groups.csv",bygroup)
    return len(bygroup)


def execute(runid, resume=False):
    global torch
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_OFFLINE="1",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    import torch
    from safetensors.torch import save as tensor_bytes, load_file
    import experiment22_settings as settings
    from gobreed_model import build_model
    from shared_gpu import check_idle, Watch
    import transformers

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(ROOT==Path("/home/user/codex-gpu/projects/GoBreed") and re.fullmatch(r"experiment22-s42-[0-9]{8}T[0-9]{6}Z",runid), "Wrong run directory")
    output=safe(ROOT/"Results"/runid)
    weights=safe(ROOT/"Checkpoints"/runid)
    check(not (output/"verified.json").exists(), "Completed run already verified")
    check(sha(settings.CONFIG)==CFG_HASH, "Wrong training recipe")
    config=settings.load_config()
    audit_path = safe(ROOT/"Results"/"experiment22-views-42bfb3ae501a.json")
    passed = json.loads(audit_path.read_bytes())
    check(passed["status"]=="PASS" and passed["validation_byte_matches"]==605 and
          passed["worker_replay"]==2928 and passed["test_images_loaded"]==0, "Missing preflight")
    for k in ("augmented_pipeline.py","augmentation_parameters.py","verify_views.py","experiment22.json"):
        check(sha(HERE/k)==passed["files"][k], "Unverified input code")
    classes=config["data"]["classes"]
    seed=config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    limit=config["schedule"]["max_epochs"]
    check_idle()
    print(now(),"Checking weights, split assignments and head seed",flush=True)
    train,val=settings.loaders(config)
    audit_data(train,val)
    net=build_model(encoder_dtype=torch.bfloat16, seed=seed)
    check(head_id(net.head)==HEAD_HASH, "Wrong initial head")
    net.info.update(preprocessing="Full frame, training-only online augmentation, deterministic validation",
                    augmentation_sha256=sha(HERE/"augmented_pipeline.py"),preflight_sha256=sha(audit_path))
    if not resume:
        check(not output.exists() and not weights.exists(), "Run ID already exists")
        output.mkdir(mode=0o700)
        weights.mkdir(mode=0o700)
        emit(output/"settings.json",config)
        emit(output/"start.json",dict(run=runid,started_utc=now(),model=net.info,
            settings_sha256=CFG_HASH,head_start_sha256=HEAD_HASH,torch=str(torch.__version__),
            transformers=transformers.__version__,cuda_runtime=torch.version.cuda,
            code={s:sha(HERE/s) for s in ("train_official.py","gobreed_model.py","experiment22_settings.py",
                "shared_gpu.py","checkpoint.py","experiment22.json","augmentation_parameters.py","augmented_pipeline.py","verify_views.py")},
            test_images_used=0,loader_workers=2,live_image_loading=True,process_cap=0.25))
    else:
        check(output.is_dir() and weights.is_dir() and json.loads((output/"settings.json").read_bytes())==config,
              "Resume settings differ")
    history=[]
    selection=settings.Selection(config)
    with Watch() as guard:
        check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"Expected one BF16 GPU")
        torch.cuda.set_per_process_memory_fraction(.25,0)
        guard.check(poll=True)
        net=net.cuda()
        loss_fn,opt,sched=settings.make_components(net,config)
        versions=[p._version for p in net.encoder.parameters()]
        start_epoch=1
        if resume and (weights/"last.pt").exists():
            s=read_state(weights/"last.pt",runid)
            net.head.load_state_dict(s["head"],strict=True)
            opt.load_state_dict(s["optimizer"])
            sched.load_state_dict(s["scheduler"])
            history=s["history"]
            selection.__dict__.update(s["selection"])
            train.generator.set_state(s["train_rng"])
            val.generator.set_state(s["val_rng"])
            torch.set_rng_state(s["torch_rng"])
            torch.cuda.set_rng_state(s["cuda_rng"])
            random.setstate(s["python_rng"])
            start_epoch=s["epoch"]+1
            check(len(history)==start_epoch-1,"Resume history mismatch")
            if history[-1]["stop"]:
                start_epoch=limit+1
        print(now(),runid,guard.start["name"],"starting at epoch",start_epoch,flush=True)
        for epoch in range(start_epoch,limit+1):
            guard.check(poll=True)
            torch.cuda.reset_peak_memory_stats()
            lr=opt.param_groups[0]["lr"]
            train.set_epoch(epoch)
            tr,_=epoch_pass(net,train,"train",loss_fn,opt,guard,classes)
            check(train.dataset.epoch==epoch, "Wrong augmentation epoch")
            va,_=epoch_pass(net,val,"val",loss_fn,opt,guard,classes)
            check(versions==[p._version for p in net.encoder.parameters()]
                  and all(p.grad is None for p in net.encoder.parameters()), "Encoder updated")
            check(all(int(opt.state[p]["step"].item())==92*epoch for p in net.head.parameters()),
                  "Wrong update count")
            save,stop=selection.update(epoch,va["macro_f1"],va["loss"])
            patience=epoch-selection.improved_at
            history.append(dict(epoch=epoch,augmentation_epoch=train.dataset.epoch,lr=lr,train=tr,val=va,updates=92*epoch,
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
        csv_out(output/"confusion_matrix.csv",[dict(actual=name,**dict(zip(classes,row)))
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


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    os.nice(10)
    with safe(ROOT/".tmp"/"experiment21-benchmark.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.run_id,args.resume)
