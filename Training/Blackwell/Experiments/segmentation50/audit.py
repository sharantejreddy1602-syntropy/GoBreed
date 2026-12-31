"""Recompute the 50-image pilot from saved raw outputs, using only CPU.
Run from either GoBreed layout with the Python environment listed in README.md.
The default mode checks the published tables. --write creates them if absent.
"""
import json, hashlib, csv, io, statistics, sys
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
cv2.setNumThreads(1)
experiment = Path(__file__).resolve().parent
base = experiment.parents[1]
run = base / "Results" / "seg50-20261228T183134Z"
models = ("yolo", "rf")
features = ("body", "face", "horn", "ear", "lower_leg")
# Click positions on original photographs before inspecting the masks.
# Each frame is (left, top, displayed width, displayed height) on the 400x300 grid.
frames = [[0,0,400,300],[0,38,400,225],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,37,400,226],[0,38,400,225],[0,38,400,225],[0,38,400,225],[0,38,400,225],[0,0,400,300],[0,38,400,225],[0,16,400,269],[36,0,327,300],[0,20,400,261],[0,16,400,267],[0,34,400,231],[0,38,400,224],[0,0,400,300],[0,0,400,300],[0,38,400,225],[2,0,396,300],[0,38,400,225],[0,38,400,225],[0,38,400,225],[0,-50,400,400],[0,34,400,231],[50,0,300,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,0,400,300],[0,38,400,225]]
marks = [[[181,88],[235,106],None,[218,86],[200,161]],[[132,118],[317,192],[295,112],[283,169],[80,218]],[[139,97],[242,111],[230,58],[226,87],[166,186]],[[133,83],[241,165],None,None,[100,191]],[[239,110],[123,105],[185,80],[182,109],[204,175]],[[149,108],[192,90],[167,58],[170,76],[172,207]],[[159,76],[208,115],None,[172,88],[187,195]],[[152,82],[264,142],None,None,[125,169]],[[171,70],[102,151],None,[124,136],[154,165]],[[238,90],[131,177],None,[153,160],[200,175]],[[155,109],[315,109],[260,84],[290,118],None],[[217,132],[55,76],[103,68],[89,120],[153,265]],[[183,174],[38,143],[82,113],[72,149],[330,270]],[[253,130],[75,48],[111,52],[26,80],[163,248]],[[151,149],[320,74],[253,84],[277,117],[246,255]],[[196,105],[290,135],None,[279,127],[157,250]],[[145,131],None,None,[285,90],[207,207]],[[225,108],[61,45],None,[85,79],[151,228]],[[162,164],[273,97],[215,119],[252,142],[121,223]],[[251,118],None,[131,37],None,[192,216]],[[219,93],[71,100],[110,47],None,[180,177]],[[288,207],[205,133],None,[177,115],None],[[200,138],[112,91],[128,73],None,[166,230]],[[244,199],[145,191],[161,139],[119,172],None],[[265,100],[183,183],[195,110],[216,149],[295,185]],[[270,150],None,None,None,[303,222]],[[229,184],[47,181],[89,121],[84,155],None],[[267,111],[105,107],[139,38],[161,65],[216,249]],[[246,111],[99,166],[86,86],[128,145],[190,192]],[[235,138],[146,93],[140,53],[174,91],[190,218]],[[135,112],[340,114],[308,64],[316,85],[192,239]],[[244,130],[114,106],[127,65],[146,83],[332,218]],[[132,138],[201,211],None,[217,204],[96,210]],[[212,113],[106,164],[85,134],[73,156],[292,205]],[[182,171],[281,118],[245,76],[216,85],[110,227]],[[178,120],[84,100],None,[118,89],[255,184]],[[243,132],[72,83],None,None,[182,242]],[[222,137],[125,121],None,None,[270,220]],[[147,125],[275,206],None,[232,194],[86,228]],[[183,121],[322,66],None,[287,57],[235,221]],[[263,116],[54,91],[82,17],[104,75],[374,235]],[[259,160],[127,134],[162,97],[90,132],None],[[163,140],[316,94],[280,56],[286,73],[226,220]],[[214,145],[81,88],None,[111,85],[161,219]],[[244,124],[137,115],None,None,[280,197]],[[209,133],[319,100],None,None,[254,220]],[[195,92],[325,81],None,None,[132,219]],[[242,133],[67,83],None,[87,92],[176,221]],[[210,123],[79,88],None,[110,78],[165,218]],[[217,138],[46,81],None,[95,76],None]]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read_json(p):
    return json.loads(p.read_bytes())
def encode(rows):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")
def save(name, data):
    p=run/name
    if "--write" in sys.argv and not p.exists():
        with p.open("xb") as stream:
            stream.write(data)
    assert p.read_bytes()==data, name
check=read_json(run/"source-hashes.json")
assert len(check)==209 and all(digest(run/s)==h for s,h in check.items())
sample=experiment/"review-sample.csv"
with sample.open(encoding="utf-8-sig") as f:
    photos=list(csv.DictReader(f))
assert len(photos)==len(frames)==len(marks)==len({a["split_group"] for a in photos})==50
assert all(a["split"]=="train" for a in photos) and sorted(Counter(a["breed"] for a in photos).values())==[10]*5
raw={k:read_json(run/k/"metrics.json") for k in models}
assert raw["yolo"]["orders"]==raw["rf"]["orders"] and raw["yolo"]["warmup"]==raw["rf"]["warmup"]
timings=[]
for k,m in raw.items():
    assert m["status"]=="PASS" and m["run"]==run.name and m["other_job_seen"] is False and len(m["items"])==50
    assert (m["dtype"],m["batch"],m["threshold"],m["resolution"],m["reps"])==("fp32",1,0.5,768,5)
    assert m["sample_sha256"]==digest(sample) and m["script_sha256"]==digest(experiment/"benchmark_v2.py")
    assert len(m["warmup"])==12 and (m["validation_used"],m["test_used"])==(0,0)
    values=[]
    for j,ids in enumerate(m["orders"]):
        assert sorted(ids)==list(range(1,51))
        for n,i in enumerate(ids):
            a=m["items"][i-1]
            assert a["id"]==i and len(a["times_ms"])==5 and a["repeat_ids_equal"]
            dt=a["times_ms"][j]
            assert dt>0
            values.append(dt)
            timings.append(dict(model=m["model"],repeat=j+1,position=n+1,review_index=i,breed=a["breed"],latency_ms=round(dt,6)))
    assert len(values)==250
    for q,v in dict(mean_ms=statistics.mean(values),median_ms=statistics.median(values),p95_ms=float(np.percentile(values,95)),fps=1000/statistics.mean(values)).items():
        assert abs(m["summary"][q]-v)<1e-6
    assert sum(x["cows"] for x in m["items"])==m["summary"]["cow_masks"]
    assert sum(x["cows"]>1 for x in m["items"])==m["summary"]["multi"]
points=[]
audit=[]
for j,(photo,frame,targets) in enumerate(zip(photos,frames,marks,strict=True)):
    i=j+1
    w,h=raw["rf"]["items"][j]["size"]
    dx,dy,sw,sh=frame
    row=dict(review_index=i,breed=photo["breed"],animal_id=photo["animal_id"],relative_path=photo["relative_path"],width=w,height=h)
    masks={}
    for k in models:
        a=raw[k]["items"][j]
        assert int(photo["review_index"])==i and a["image_sha256"]==photo["sha256"] and a["breed"]==row["breed"] and a["size"]==[w,h]
        ds=[d for d in a["detections"] if d["label"]=="cow"]
        assert len(ds)==a["cows"] and all(d["score"]>=.5 for d in ds)
        main=max(ds,key=lambda d:(d["pixels"],d["score"]),default={})
        assert a["primary"]==main.get("id")
        row[k+"_masks"]=len(ds)
        row[k+"_primary"]=main.get("mask","")
        row[k+"_confidence"]=round(main["score"],5) if main else ""
        row[k+"_mean_ms"]=round(statistics.mean(a["times_ms"]),4)
        row[k+"_area_fraction"]=round(main["pixels"]/(w*h),5) if main else ""
        masks[k]=None
        for d in ds:
            p=run/k/d["mask"]
            assert digest(p)==d["sha256"]
            mask=cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
            assert mask.shape==(h,w) and cv2.countNonZero(mask)==d["pixels"]>0 and int(mask.sum())==255*d["pixels"]
            if d==main:
                masks[k]=mask
    row["paired_iou"]=""
    x,y=masks.values()
    if x is not None and y is not None:
        overlap=cv2.countNonZero(cv2.bitwise_and(x,y))
        row["paired_iou"]=round(overlap/(cv2.countNonZero(x)+cv2.countNonZero(y)-overlap),6)
    active=[]
    for f,pos in zip(features,targets,strict=True):
        if pos is None:
            continue
        u,v=pos
        a,b=int((u-dx+0.5)*w/sw),int((v-dy+0.5)*h/sh)
        assert 0<=a<w and 0<=b<h
        rec=dict(review_index=i,breed=row["breed"],feature=f,x=a,y=b)
        for k,mask in masks.items():
            rec[k]=int(mask is not None and mask[b,a]!=0)
        points.append(rec)
        active.append(rec)
    assert active[0]["feature"]=="body"
    row["points"]=len(active)
    for k in models:
        row[k+"_body"]=active[0][k]
        row[k+"_hits"]=sum(g[k] for g in active)
        row[k+"_missed_points"]="|".join(g["feature"] for g in active if not g[k])
    row["fallback_choice"]="rf" if row["rf_masks"] else "yolo"
    audit.append(row)
pairs=[a for a in audit if a["paired_iou"]!=""]
overlaps=[a["paired_iou"] for a in pairs]
tally={}
for k,m in raw.items():
    missed=[a["review_index"] for a in audit if not a[k+"_masks"]]
    assert len(missed)+m["summary"]["cow_images"]==50
    tally[k]=dict(name=m["model"],**m["summary"],missed=missed,by_breed={b:sum(a[k+"_body"] for a in audit if a["breed"]==b) for b in sorted(set(a["breed"] for a in audit))})
def collect(group):
    obj={}
    for f in features+("all",):
        pool=[p for p in points if (f=="all" or p["feature"]==f) and p["review_index"] in group]
        obj[f]=dict(n=len(pool),**{k:sum(p[k] for p in pool) for k in models})
    return obj
summary=dict(run=run.name,source_files=len(check),photos=len(photos),group_count=50,training_only=True,
    gpu=raw["rf"]["gpu"]["name"],threshold=.50,input_side=768,batch=1,dtype="fp32",warmups_per_model=12,passes=5,
    models=tally,point_hits=collect(range(1,51)),point_hits_paired=collect([p["review_index"] for p in pairs]),
    rf_first_yolo_on_empty=dict(yolo_needed=[a["review_index"] for a in audit if a["fallback_choice"]=="yolo"],
        body_hits=sum(a[a["fallback_choice"]+"_body"] for a in audit),hits=sum(a[a["fallback_choice"]+"_hits"] for a in audit)),
    agreement=dict(n=len(pairs),mean_iou=statistics.mean(overlaps),median_iou=statistics.median(overlaps)),
    limits="No reference outlines. Point hits test inclusion only. IoU measures model agreement. No AP or breed accuracy measured.")
print(json.dumps({k:summary[k] for k in ("point_hits","point_hits_paired","rf_first_yolo_on_empty","agreement")},indent=1))
for a in audit:
    if a["yolo_missed_points"] or a["rf_missed_points"]:
        print(a["review_index"],a["breed"],"YOLO:",a["yolo_missed_points"],"RF:",a["rf_missed_points"])
print("Lowest agreement",[(a["review_index"],a["paired_iou"]) for a in sorted(pairs,key=lambda a:a["paired_iou"])[:9]])
if "--preview" not in sys.argv:
    save("per_image.csv",encode(audit))
    save("timings.csv",encode(timings))
    save("landmarks.csv",encode(points))
    save("summary.json",(json.dumps(summary,indent=2,allow_nan=False)+"\n").encode())
