"""Two independent GoBreed 23 classifiers, sharing only frozen features for each live batch."""
import argparse
import copy
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from collections import Counter

os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_OFFLINE="1",
                  OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E22 = ROOT / "Experiments/experiment22"
RUN22 = "experiment22-s42-20261227T053056Z"
REF = ROOT / "Results" / RUN22
sys.path[:0] = [str(E22),str(ROOT)]
import torch
import transformers
from safetensors.torch import save as tensor_bytes, load_file
import experiment22_settings as settings
import train_official as prev
from train_official import (check, safe, now, emit, atomic, sha, head_id, score, log_history,
                            save_state, audit_data, csv_out, validation_files)
from shared_gpu import check_idle, Watch
from gobreed_model import build_model

prev.torch = torch


def load(path):
    return json.loads(safe(path).read_bytes())


def configs():
    reference = settings.load_config()
    start = load(REF/"start.json")
    check(reference==load(REF/"settings.json") and sha(settings.CONFIG)==prev.CFG_HASH==start["settings_sha256"],
          "Baseline recipe changed")
    check(load(REF/"verified.json")["status"]=="PASS","No verified reference")
    for name,digest in start["code"].items():
        check(sha(E22/name)==digest, "Experiment 22 dependency changed: "+name)
    audit = ROOT/"Results"/"experiment22-views-42bfb3ae501a.json"
    record = load(audit)
    check(sha(audit)==start["model"]["preflight_sha256"] and record["worker_replay"]==2928
          and record["validation_byte_matches"]==605 and record["test_images_loaded"]==0, "Loader audit")
    train, val = settings.loaders(reference)
    audit_data(train,val)
    counts = Counter(r["breed"] for r in train.dataset.rows)
    classes = reference["data"]["classes"]
    freq = [counts[name] for name in classes]
    check(freq==[332,1447,410,183,556] and sum(freq)==2928, "Training counts")
    recipes = {}
    for letter,power in (("a",0.5),("b",1.0)):
        c = load(HERE/f"experiment23{letter}.json")
        w = [(len(train.dataset)/(len(classes)*n))**power for n in freq]
        check(c["experiment"]=="23."+letter and c["weighting"]["power"]==power and
              c["weighting"]["training_counts"]==freq and c["weighting"]["matched_run"]==RUN22 and
              c["weighting"]["source"]=="train" and c["weighting"]["validation"]=="unweighted","Weight plan")
        check(c["loss"]["class_weights"]==w, "Weight ordering")
        same = copy.deepcopy(c)
        del same["weighting"]
        same.update(experiment=reference["experiment"],name=reference["name"])
        same["loss"]["class_weights"] = None
        check(same==reference, "A setting other than training weights differs")
        recipes[letter]=c
    return reference, recipes, train, val


def weighted_loss(c, device):
    return torch.nn.CrossEntropyLoss(weight=torch.tensor(c["loss"]["class_weights"],device=device,
               dtype=torch.float32),label_smoothing=c["loss"]["label_smoothing"],reduction=c["loss"]["reduction"])


def preflight(recipes):
    # No model updates. Confirm normalization, per-class gradient scaling and early stopping.
    for label,c in recipes.items():
        criterion=weighted_loss(c,"cpu")
        target=torch.tensor([0,1,1,2,3,4,3,1])
        z=(torch.arange(40,dtype=torch.float32).reshape(8,5).sin()).requires_grad_()
        loss=criterion(z,target)
        weights=criterion.weight[target]
        probs=z.detach().softmax(-1)
        manual=-(weights*probs[torch.arange(8),target].log()).sum()/weights.sum()
        torch.testing.assert_close(loss.detach(),manual)
        grad,=torch.autograd.grad(loss,z)
        expected=(probs-torch.nn.functional.one_hot(target,5))*weights[:,None]/weights.sum()
        torch.testing.assert_close(grad,expected)
        sel=settings.Selection(c)
        for epoch in range(1,14):
            save,stop=sel.update(epoch,0.5 if epoch<6 else 0.6,0.7 if epoch==7 else 0.8)
            check(save==(epoch in [1,6,7]) and stop==(epoch==13),"Invalid patience or tie-break")
        sel=settings.Selection(c)
        check([sel.update(i,.5,.8)[1] for i in range(1,11)]==[False]*9+[True],"Minimum epochs")
        print("Preflight passed for 23."+label, c["loss"]["class_weights"],flush=True)


class Trial:
    def __init__(self, letter, stamp, c, model, base, guard):
        self.run=f"experiment23{letter}-s42-{stamp}"
        self.cfg=c
        self.letter=letter
        self.directory=safe(ROOT/"Results"/self.run)
        self.weights=safe(ROOT/"Checkpoints"/self.run)
        self.cfg_hash=sha(HERE/f"experiment23{letter}.json")
        self.head=model.head
        self.model_info=copy.deepcopy(model.info)
        self.val_loss,self.opt,self.sched=settings.make_components(model,base)
        self.criterion=weighted_loss(c,self.head.weight.device)
        check(self.val_loss.weight is None and self.criterion.weight is not None,"Loss scope")
        check(head_id(self.head)==prev.HEAD_HASH,"Wrong initial head")
        self.select=settings.Selection(c)
        self.history=[]
        self.done=False
        for folder in (self.directory,self.weights):
            folder.mkdir(mode=0o700)
        emit(self.directory/"settings.json",c)
        emit(self.directory/"start.json",dict(run=self.run,started_utc=now(),model=self.model_info,
             settings_sha256=self.cfg_hash,head_start_sha256=head_id(self.head),torch=str(torch.__version__),
             transformers=transformers.__version__,cuda_runtime=torch.version.cuda,reference_run=RUN22,
             code={s:sha(HERE/s) for s in ("train_pair.py","experiment23a.json","experiment23b.json")},
             dependencies=load(REF/"start.json")["code"],test_images_used=0,loader_workers=2,
             live_image_loading=True,process_cap=.25,validation_loss="unweighted cross entropy",
             classifier="independent linear head",shared_encoder="frozen, identical per-batch inputs",
             initial_gpu=guard.start))

    def checkpoint(self,epoch,tr,va,train,val):
        lr=self.opt.param_groups[0]["lr"]
        check(all(int(self.opt.state[p]["step"].item())==92*epoch for p in self.head.parameters()),"Step count")
        save,stop=self.select.update(epoch,va["macro_f1"],va["loss"])
        patience=epoch-self.select.improved_at
        self.history.append(dict(epoch=epoch,augmentation_epoch=train.dataset.epoch,lr=lr,train=tr,val=va,
            updates=92*epoch,improved=save,best_epoch=self.select.best_epoch,patience=patience,stop=stop,
            completed_utc=now(),peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1)))
        if epoch<self.cfg["schedule"]["max_epochs"] and not stop:
            self.sched.step()
        state=dict(run=self.run,epoch=epoch,history=self.history,head=self.head.state_dict(),
            head_sha256=head_id(self.head),model=self.model_info,settings_sha256=self.cfg_hash,config=self.cfg,
            optimizer=self.opt.state_dict(),scheduler=self.sched.state_dict(),selection=self.select.__dict__.copy(),
            train_rng=train.generator.get_state(),val_rng=val.generator.get_state(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate())
        if save:
            save_state(self.weights/"best.pt",state)
        save_state(self.weights/"last.pt",state)
        log_history(self.directory,self.history,self.cfg["data"]["classes"])
        self.done=stop or epoch==self.cfg["schedule"]["max_epochs"]
        print(f"{now()} 23.{self.letter} epoch {epoch:02d} lr {lr:.8f} val_loss {va['loss']:.5f} "
              f"val_acc {va['accuracy']:.5f} macro_F1 {va['macro_f1']:.6f} "
              f"Ongole {va['confusion_matrix'][3][3]}/39 best {self.select.best_epoch} "
              f"patience {patience}/7"+(" STOP" if self.done else ""),flush=True)

    def restore(self):
        best=torch.load(self.weights/"best.pt",map_location="cpu",weights_only=True)
        last=torch.load(self.weights/"last.pt",map_location="cpu",weights_only=True)
        for state in (best,last):
            check(state["run"]==self.run and state["settings_sha256"]==self.cfg_hash,"Checkpoint identity")
        check(best["epoch"]==self.select.best_epoch and last["epoch"]==len(self.history),"Checkpoint selection")
        self.head.load_state_dict(best["head"],strict=True)
        info=self.model_info
        meta=dict(encoder=info["repo"],revision=info["revision"],run=self.run,epoch=str(best["epoch"]),
                  classes=json.dumps(self.cfg["data"]["classes"]),feature="CLS",settings_sha256=self.cfg_hash,
                  source=info["sha256"]["model.safetensors"])
        path=self.weights/"best_head.safetensors"
        atomic(path,tensor_bytes({k:v.detach().cpu().contiguous() for k,v in self.head.state_dict().items()},
                                metadata=meta))
        self.head.load_state_dict(load_file(path,device="cpu"),strict=True)
        check(head_id(self.head)==best["head_sha256"]!=prev.HEAD_HASH,"Exported head mismatch")

    def verify(self,va,z,val,guard):
        b=self.select.best_epoch
        ref=self.history[b-1]["val"]
        check(va["confusion_matrix"]==ref["confusion_matrix"] and abs(va["loss"]-ref["loss"])<1e-5,
              "Replayed predictions differ")
        classes=self.cfg["data"]["classes"]
        groups=validation_files(self.directory,val.dataset,z,classes)
        check(groups==69, "Validation groups")
        csv_out(self.directory/"confusion_matrix.csv",[dict(actual=name,**dict(zip(classes,row)))
                for name,row in zip(classes,va["confusion_matrix"])])
        guard.check(poll=True)
        emit(self.directory/"verified.json",dict(run=self.run,status="PASS",completed_utc=now(),
             epochs=len(self.history),updates=92*len(self.history),best_epoch=b,
             reason="early_stopping" if self.history[-1]["stop"] else "maximum_epochs",
             last_improvement=self.select.improved_at,patience=self.history[-1]["patience"],
             best_validation=va,validation_groups=groups,test_images_used=0,best_replayed=True,
             backbone_frozen=True,best_head_sha256=head_id(self.head),initial_head_sha256=prev.HEAD_HASH,
             peak_step_allocated_mib=max(h["peak_mib"] for h in self.history),
             checkpoints={f:sha(self.weights/f) for f in ("best.pt","last.pt","best_head.safetensors")},
             monitor_samples=guard.samples,initial_gpu=guard.start,competing_job_detected=False))
        print("VERIFIED",self.run,"best",b,"macro F1",va["macro_f1"],"accuracy",va["accuracy"],flush=True)


def run_pass(net, trials, loader, mode, guard, classes):
    training=mode=="train"
    check(mode in ("train","val") and loader.dataset.split==mode,"Forbidden split")
    net.encoder.eval()
    logs={t:dict(z=[],loss=[],weighted=[],mass=[]) for t in trials}
    labels=[]
    for t in trials:
        t.head.train(training)
    began=time.perf_counter()
    with torch.set_grad_enabled(training):
        for pixels,target in loader:
            guard.check()
            y=target.cuda()
            features=net.features(pixels.cuda())
            check(not features.requires_grad and not net.encoder.training,"Encoder must stay frozen")
            labels.append(target)
            for t in trials:
                item=logs[t]
                if training:
                    t.opt.zero_grad(set_to_none=True)
                z=t.head(features)
                ce=t.val_loss(z.detach(),y)
                if training:
                    loss=t.criterion(z,y)
                    loss.backward()
                    check(torch.isfinite(loss).item() and all(torch.isfinite(p.grad).all().item()
                          for p in t.head.parameters()),"Invalid update")
                    t.opt.step()
                    mass=t.criterion.weight[y].sum().double()
                    item["weighted"].append(loss.detach().double()*mass)
                    item["mass"].append(mass)
                item["z"].append(z.detach())
                item["loss"].append(ce.detach()*len(target))
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-began
    guard.check(poll=True)
    if training:
        check(len(loader)==92 and len(labels[-1])==16,"Training coverage")
    else:
        check(len(loader)==19 and len(labels[-1])==29 and
              torch.equal(torch.cat(labels),torch.tensor(loader.dataset.targets)),"Validation order")
    result={}
    for t,item in logs.items():
        metrics,z=score(labels,item["z"],item["loss"],classes)
        check(metrics["images"]==len(loader.dataset) and metrics["batches"]==len(loader),"Incomplete pass")
        if training:
            # Keep 'loss' comparable to Experiment 22. Record the weighted objective separately.
            metrics["weighted_loss"]=float(torch.stack(item["weighted"]).sum()/torch.stack(item["mass"]).sum())
            check(math.isfinite(metrics["weighted_loss"]),"Non-finite training loss")
        metrics.update(seconds=round(elapsed,4),images_per_s=round(len(loader.dataset)/elapsed,3))
        result[t]=(metrics,z)
    return result


def execute(stamp,check_only):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(ROOT==Path("/home/user/codex-gpu/projects/GoBreed") and re.fullmatch(r"[0-9]{8}T[0-9]{6}Z",stamp),
          "Run directory")
    random.seed(42)
    torch.manual_seed(42)
    reference,recipes,train,val=configs()
    preflight(recipes)
    if check_only:
        return
    check_idle()
    info=load(REF/"start.json")
    model=build_model(encoder_dtype=torch.bfloat16,seed=reference["seed"])
    model.info.update(preprocessing=info["model"]["preprocessing"],augmentation_sha256=sha(E22/"augmented_pipeline.py"),
                      preflight_sha256=sha(ROOT/"Results"/"experiment22-views-42bfb3ae501a.json"))
    check(model.info==info["model"], "Wrong base encoder or loader")
    head_copy=copy.deepcopy(model.head)
    check(head_id(model.head)==head_id(head_copy)==info["head_start_sha256"],"Starting head differs")
    with Watch() as guard:
        check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),"Expected one BF16 GPU")
        torch.cuda.set_per_process_memory_fraction(0.25,0)
        guard.check(poll=True)
        model=model.cuda()
        first=Trial("a",stamp,recipes["a"],model,reference,guard)
        model.head=head_copy.cuda()
        second=Trial("b",stamp,recipes["b"],model,reference,guard)
        check(first.head.weight.data_ptr()!=second.head.weight.data_ptr() and first.opt is not second.opt
              and first.sched is not second.sched, "Classifiers must be independent")
        trials=[first,second]
        classes=reference["data"]["classes"]
        versions=[p._version for p in model.encoder.parameters()]
        print(now(),"Started",first.run,second.run,guard.start["name"],flush=True)
        for epoch in range(1,reference["schedule"]["max_epochs"]+1):
            active=[t for t in trials if not t.done]
            if not active:
                break
            guard.check(poll=True)
            torch.cuda.reset_peak_memory_stats()
            train.set_epoch(epoch)
            tr=run_pass(model,active,train,"train",guard,classes)
            check(train.dataset.epoch==epoch,"Wrong augmentation epoch")
            va=run_pass(model,active,val,"val",guard,classes)
            check(versions==[p._version for p in model.encoder.parameters()]
                  and all(p.grad is None for p in model.encoder.parameters()),"Frozen encoder changed")
            for t in active:
                t.checkpoint(epoch,tr[t][0],va[t][0],train,val)
        check(all(t.done for t in trials),"Interrupted run")
        for t in trials:
            t.restore()
        replay=run_pass(model,trials,val,"val",guard,classes)
        for t in trials:
            t.verify(*replay[t],val,guard)
        print("BOTH VERIFIED",now(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--stamp",required=True)
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    os.nice(10)
    with safe(ROOT/".tmp"/"experiment21-benchmark.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.stamp,args.check_only)
