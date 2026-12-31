"""CPU preflight for actual training and validation views. No training or test inference."""
import csv
import hashlib
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import augmented_pipeline as aug
from augmented_pipeline import require, base, torch, np, Image


def sha_tensor(x):
    return hashlib.sha256(x.numpy().astype("<f4", copy=False)).hexdigest()


def validate_tensor(x, rec, v):
    require(x.dtype == torch.float32 and x.is_contiguous() and tuple(x.shape) == (3,224,224), "Tensor layout")
    a = x.numpy()
    lo = -aug.MEAN[:,0,0] / aug.STD[:,0,0]
    hi = (1-aug.MEAN[:,0,0]) / aug.STD[:,0,0]
    require(np.all(a.min((1,2)) >= lo - 1e-6) and np.all(a.max((1,2)) <= hi + 1e-6),
            "Invalid channel range or non-finite pixel")
    w,h = int(rec["resized_width"]),int(rec["resized_height"])
    if v["scale"] == 1 and v["degrees"] == v["dx"] == v["dy"] == 0:
        l,t = (224-w)//2, (224-h)//2
        require(not (a[:,:t].any() or a[:,t+h:].any() or a[:,:,:l].any() or a[:,:,l+w:].any()), "Padding")
    else:
        theta = math.radians(v["degrees"])
        c,s = math.cos(theta),math.sin(theta)
        hw,hh = w*v["scale"]/2, h*v["scale"]/2
        cx,cy = 112+v["dx"],112+v["dy"]
        for i in (-1,1):
            for j in (-1,1):
                xx,yy = cx+c*i*hw+s*j*hh, cy-s*i*hw+c*j*hh
                require(-1e-8<=xx<=224+1e-8 and -1e-8<=yy<=224+1e-8, "Corner outside canvas")
        u = np.arange(224, dtype=float)+0.5
        xx,yy = u[None,:]-cx,u[:,None]-cy
        outside = (np.abs(c*xx-s*yy)>hw+1e-8)|(np.abs(s*xx+c*yy)>hh+1e-8)
        require(not a[:,outside].any(), "Non-neutral padding")
    require(np.any(a != 0), "Empty photo")


def checks():
    # Exercise both light and dark extremes, including signals brighter than one before contrast.
    raw = np.array([[[0,65,255],[230,15,14],[180,191,132]],[[255,255,255],[3,40,98],[125,108,0]]],np.uint8)
    for b,c in [(0.95,1.05),(1.05,0.95),(1.05,1.05),(0.95,0.95),(1,1)]:
        y = raw.astype(np.float64) / 255 * b
        m = (y @ np.array([.299,.587,.114])).mean()
        ref = np.clip(m+c*(y-m),0,1)*255
        out = np.asarray(aug.color_adjust(Image.fromarray(raw), b, c))
        require(np.max(np.abs(out-ref))<=0.500001, "Color rounding")
    # Track four known color markers to check direction, sign and transform center.
    for flip,angle,dx,dy in [(True,5,-5,5),(False,-5,5,-5),(True,0,0,0)]:
        src = np.zeros((168,224,3),np.uint8)
        marks=[(22,23,(255,10,10)),(200,21,(10,255,10)),(21,145,(10,10,255)),(202,145,(240,241,242))]
        for x,y,rgb in marks:
            src[y-6:y+7,x-6:x+7] = rgb
        v=dict(flip=flip,degrees=angle,dx=dx,dy=dy,brightness=1.,contrast=1.,scale=.85 if angle else 1.)
        rec=dict(width=224,height=168,resized_width=224,resized_height=168)
        out,_=aug.render(Image.fromarray(src),rec,v)
        validate_tensor(out,rec,v)
        image = (out.numpy()*aug.STD+aug.MEAN)*255
        for x,y,rgb in marks:
            a,b = (x+.5-112)*(-1 if flip else 1),y+.5-84
            r = math.radians(angle)
            px = int(112+dx+v["scale"]*(math.cos(r)*a+math.sin(r)*b))
            py = int(112+dy+v["scale"]*(-math.sin(r)*a+math.cos(r)*b))
            require(np.max(np.abs(image[:,py,px]-rgb))<1.1, "Marker moved incorrectly")


def verify(destination):
    started = time.monotonic()
    torch.set_num_threads(1)
    checks()
    train,val = aug.loaders(aug.CFG)
    require(train.num_workers==val.num_workers==2 and len(train)==92 and len(val)==19,"Wrong batches")
    require(type(val.dataset) is base.GoBreedDataset, "Augmented validation")
    require(aug.make_loader("test",workers=0).dataset.__class__ is base.GoBreedDataset, "Augmented test")
    with aug.INDEX.open(encoding="utf-8-sig",newline="") as stream:
        vr = [r for r in csv.DictReader(stream) if r["split"]=="val"]
    require(len(vr)==605,"Validation reference")
    nv = 0
    for pixels,targets in val:
        for x,y in zip(pixels,targets):
            rec=vr[nv]
            require(sha_tensor(x)==rec["tensor_sha256"] and int(y)==int(rec["class_id"]), "Validation changed")
            nv+=1
    require(nv==605, "Partial validation")
    print("All 605 validation tensors and labels match before augmentation.",flush=True)
    ids = torch.utils.data.DataLoader(range(len(train.dataset)),batch_size=32,shuffle=True,
                generator=torch.Generator().manual_seed(42),num_workers=0)
    reports = []
    digest_by_epoch = []
    orders = []
    for epoch in (1,2):
        # Use the same shuffle generator consumption as Experiment 21.
        reference = [int(i) for bucket in ids for i in bucket]
        require(sorted(reference)==list(range(2928)), "Reference order")
        orders.append(reference)
        tally,breeds = Counter(),Counter()
        tensor_ids,offset,unchanged,corrected,distinct = {},0,0,0,0
        for pixels,targets in train:
            require(train.dataset.epoch==epoch, "Epoch did not advance")
            for x,y in zip(pixels,targets):
                i = reference[offset]
                rec = train.dataset.records[i]
                require(int(y)==int(rec["class_id"]), "Class or order mismatch")
                view = train.dataset.parameters(i)
                validate_tensor(x,rec,view)
                digest = sha_tensor(x)
                if not view["active"]:
                    require(digest==rec["tensor_sha256"], "Identity path changed")
                    unchanged+=1
                if digest!=rec["tensor_sha256"]:
                    distinct+=1
                tensor_ids[i]=digest
                corrected+=int(rec["clockwise_degrees"]!="0")
                tally.update(view["active"])
                breeds[rec["breed"]]+=1
                offset+=1
        require(offset==len(tensor_ids)==2928 and len(tally)==6 and corrected==53, "Partial training pass")
        require(torch.equal(train.generator.get_state(),ids.generator.get_state()),"Shuffle RNG changed")
        record=dict(epoch=epoch,train_images=offset,batches=92,last_batch=len(targets),breeds=dict(breeds),
                    operations=dict(tally),no_operation=unchanged,changed_from_original=distinct,
                    camera_corrections=corrected,neutral_padding=True,within_frame=True,
                    order_sha256=hashlib.sha256(np.array(reference,dtype="<i4").tobytes()).hexdigest(),
                    tensor_digest=hashlib.sha256("".join(tensor_ids[i] for i in range(2928)).encode()).hexdigest())
        require(len(targets)==16 and distinct>2300, "Unexpected coverage")
        print(json.dumps(record),flush=True)
        reports.append(record)
        digest_by_epoch.append(tensor_ids)
    changed=sum(digest_by_epoch[0][i]!=digest_by_epoch[1][i] for i in range(2928))
    require(changed>2400, "Views did not refresh")
    # Compare both loader workers against one direct worker across every first-epoch photo.
    replay=aug.make_loader("train",workers=0)
    num=0
    for pixels,targets in replay:
        for x,y in zip(pixels,targets):
            i=orders[0][num]
            require(sha_tensor(x)==digest_by_epoch[0][i] and int(y)==train.dataset.targets[i], "Worker mismatch")
            num+=1
    require(num==2928,"Replay coverage")
    replay.dataset.set_epoch(2)
    for i in range(0,2928,47):
        require(sha_tensor(replay.dataset[i][0])==digest_by_epoch[1][i], "Epoch resume mismatch")
    record=dict(status="PASS",checks="Live RGB images, CPU loader, no training",epochs=reports,
        changed_between_epochs=changed,worker_replay=num,validation_byte_matches=nv,
        test_images_loaded=0,optimizer_steps=0,channel_range=True,geometry_markers=True,
        identity_exact=True,matched_shuffle=True,color_reference=True,elapsed_seconds=round(time.monotonic()-started,2),
        files={p.name:aug.digest(p) for p in (HERE/"augmented_pipeline.py",HERE/"augmentation_parameters.py",
              HERE/"experiment22.json",HERE/"verify_views.py",Path(base.__file__),aug.INDEX)})
    result=Path(destination).resolve()
    require(not result.exists() and result.parent.is_dir(),"Use a fresh verification destination")
    with result.open("x",encoding="utf8") as f:
        json.dump(record,f,indent=2)
    print("PASS",num,"single-worker matches,",changed,"changed across epochs,",record["elapsed_seconds"],"seconds",flush=True)


if __name__=="__main__":
    verify(sys.argv[1])
