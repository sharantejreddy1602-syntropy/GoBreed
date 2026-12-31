"""Reconstruct validation metrics and compare the exact same photos. No image decoding."""
from pathlib import Path
from collections import Counter,defaultdict
import os,sys,json,math,statistics,hashlib,csv,io
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mask_io as m
import numpy as np

names=['Bargur','Gir','Hallikar','Ongole','Tharparkar']
labels=names+['abstain']
ref23='experiment23c-s42-20261228T133317Z'
key=('animal_id','split_group','breed','keep_together','relative_path')
def check(ok,reason):
    if not ok:
        raise RuntimeError(reason)

def js(p):
    return json.loads(p.read_bytes())

def scores(rows,col):
    cm=np.zeros((5,6),dtype=np.int64)
    for r in rows:
        cm[names.index(r['breed']),labels.index(r[col])]+=1
    tp=np.diag(cm)
    n=cm.sum(axis=1)
    pred=cm.sum(axis=0)[:5]
    p=tp/np.maximum(1,pred)
    r=tp/np.maximum(1,n)
    f=2*tp/np.maximum(1,n+pred)
    return dict(images=len(rows),classified=int(cm[:,:5].sum()),correct=int(tp.sum()),accuracy=float(tp.sum()/len(rows)),
                macro_f1=float(f.mean()),macro_precision=float(p.mean()),macro_recall=float(r.mean()),
                confusion_matrix=cm.tolist(),
                breeds={k:dict(support=int(n[i]),correct=int(tp[i]),predicted=int(pred[i]),abstained=int(cm[i,5]),
                         precision=float(p[i]),recall=float(r[i]),f1=float(f[i])) for i,k in enumerate(names)})

def validate(a,b):
    check(a['correct']==b['correct'] and a['images']==b['images'],'size or correct')
    cm=b['confusion_matrix']
    check(cm==[row[:len(cm[0])] for row in a['confusion_matrix']],'confusion')
    for k in ['accuracy','macro_f1','macro_precision','macro_recall']:
        check(abs(a[k]-b[k])<1e-10,k)
    for x in names:
        for k in ('recall','precision','f1','support'):
            check(abs(a['breeds'][x][k]-b['breeds'][x][k])<1e-10,x+' '+k)

def verify_training(out,summary,cfg,seg):
    start=js(out/'start.json')
    baseline=m.ROOT/'Results'/m.REF
    ref=js(baseline/'verified.json')
    check(summary['status']=='PASS' and summary['best_replayed'] and summary['backbone_frozen'] and
          summary['test_images_used']==seg['test_images_used']==start['test_images_used']==0 and
          summary['initial_head_sha256']==ref['initial_head_sha256'] and
          start['settings_sha256']==m.sha(out/'settings.json') and summary['run']==out.name,'identity')
    check(all(m.sha(m.HERE/k)==h for k,h in start['code'].items()),'source integrity')
    check(all(m.sha(m.ROOT/'Checkpoints'/out.name/k)==h for k,h in summary['checkpoints'].items()),'checkpoints')
    basecfg=js(baseline/'settings.json')
    for k in ('seed','model','loader','loss','optimizer','schedule','early_stopping','checkpoint'):
        check(cfg[k]==basecfg[k],k)
    for k,v in basecfg['data'].items():
        if k!='segmentation':
            check(cfg['data'][k]==v,'split or input settings')
    check(cfg['data']['segmentation'] and cfg['data']['mask_policy']==m.RULE and
          cfg['data']['mask_index_sha256']==seg['masks_sha256']==m.sha(out/'masks.csv'),'segmentation')
    a=js(out/'epochs.json')
    check(len(a)==summary['epochs'] and 10<=len(a)<=30,'history')
    best=None
    improved=0
    hi=-1
    for i,h in enumerate(a,1):
        val=h['val']
        check(h['epoch']==i and h['updates']==92*i,'steps')
        for s,count in [('train',2928),('val',605)]:
            b=h[s]
            check(b['images']==count and b['abstained']==seg['counts'][s].get('miss',0) and
                  b['classified']==count-b['abstained'] and sum(map(sum,b['confusion_matrix']))==count,s)
        lr=1e-5+(1e-3-1e-5)*(1+math.cos(math.pi*(i-1)/29))/2
        check(abs(h['lr']-lr)<1e-12,'learning rate')
        if val['macro_f1']>hi:
            hi,improved=val['macro_f1'],i
        k=(val['macro_f1'],-val['loss'],-i)
        save=best is None or k>best
        if save:
            best=k
        stop=i>=10 and i-improved>=7
        check(h['best_epoch']==-best[2] and h['improved']==save and h['patience']==i-improved and h['stop']==stop,'selection')
        check(not stop or i==len(a),'stop')
    check((stop or len(a)==30) and -best[2]==summary['best_epoch'] and
          summary['best_validation']['confusion_matrix']==a[-best[2]-1]['val']['confusion_matrix'],'best')
    return ref

def blocks(rows,key):
    res=defaultdict(list)
    for r in rows:
        res[r[key]].append(r)
    return res

def paired(rows):
    return {k:sum(r['outcome']==k for r in rows) for k in ('both_correct','newly_correct','newly_wrong','both_wrong')}

def interval(rows,col):
    # Paired resampling of whole validation split groups within breed, fixed seed.
    gen=np.random.default_rng(42)
    total=np.zeros((5000,2,5,6),dtype=np.int64)
    for breed in names:
        groups=list(blocks([r for r in rows if r['breed']==breed],'split_group').values())
        bygroup=np.array([[scores(g,k)['confusion_matrix'] for k in ['baseline',col]] for g in groups])
        idx=gen.integers(0,len(groups),size=(5000,len(groups)))
        total+=bygroup[idx].sum(axis=1)
    diag=np.diagonal(total,axis1=-2,axis2=-1)
    f=(2*diag/(total.sum(axis=-1)+total.sum(axis=-2)[:,:,:5])).mean(axis=-1)
    acc=diag.sum(axis=-1)/total.sum(axis=(-1,-2))
    return {name:np.quantile(100*(s[:,1]-s[:,0]),[.025,.975]).tolist() for name,s in [('macro_f1',f),('accuracy',acc)]}

def compare(out,split):
    baseline=m.ROOT/'Results'/m.REF
    context=m.ROOT/'Results'/ref23
    check(m.sha(baseline/'validation_predictions.csv')=='e6ffa5bfcac2620426df3809931681471f14aa0f02bc69d33161960de8fa5225' and
          m.sha(baseline/'verified.json')=='5b65cde05bb171352e72a594bf275a3ffdd5e6fd0b41beec1cdd0179ffbf811b','baseline hashes')
    check(m.sha(context/'validation_predictions.csv')=='ff3f7b7b81ac259311253866f4a86f6672cd4e936606fe261bcaacf0e00eb0f7' and
          m.sha(context/'verified.json')=='0862ed7aa56fdbf3c7b70e9a8a40de521eeb58c9ae662d77f155aa10a529d634','23.c hashes')
    seg,ver,cfg=[js(out/f) for f in ['segmentation.json','verified.json','settings.json']]
    other=verify_training(out,ver,cfg,seg)
    check(m.sha(split/'manifest.csv')==cfg['data']['manifest_sha256'],'manifest')
    data=[r for r in m.table(split/'manifest.csv') if r['split'] in ('train','val')]
    a,b,c=[m.table(x/'validation_predictions.csv') for x in (baseline,out,context)]
    logs=m.table(out/'masks.csv')
    check(len(data)==len(logs)==len(set(x['sha256'] for x in logs))==3533,'membership')
    check(len(a)==len(b)==len(c)==605 and m.stats(logs)==seg['counts'],'count')
    for k in ['animal_id','split_group','keep_together','sha256','pixel_sha256','canonical_sha256']:
        t,v=({r[k] for r in data if r['split']==s and r[k]} for s in ('train','val'))
        check(t.isdisjoint(v),k)
    failures=[]
    for r,item in zip(data,logs):
        check(all(item[k]==r[k] for k in ['split','breed','split_group','relative_path','sha256']),'source identifier')
        method=item['method']
        rf,yo=int(item['rf_count']),int(item['yolo_count'])
        check(int(item['yolo_tried'])==int(rf==0) and not (rf and yo),'fallback condition')
        check(method==('rf' if rf else 'yolo' if yo else 'miss'),'policy')
        if method=='miss':
            check(not item['file'] and int(item['pixels'])==0,'missing mask')
            failures.append({k:r[k] for k in ('split','breed','animal_id','split_group','relative_path','sha256')})
        else:
            check(item['file']==r['sha256']+'.png' and float(item['score'])>=.5-1e-6 and
                  0<float(item['coverage'])<=1 and int(item['pixels'])>0,'mask record')
            check(m.sha(out/'masks'/item['file'])==item['mask_sha256'],'mask hash')
    val=[r for r in data if r['split']=='val']
    items=[r for r in logs if r['split']=='val']
    paired_rows=[]
    for r,item,x,y,z in zip(val,items,a,b,c,strict=True):
        check(all(r[k]==row[k] for k in key for row in (x,y,z)),'aligned validation labels')
        check(y['sha256']==r['sha256'] and y['method']==item['method'],'aligned source')
        for raw in (x,y,z):
            check(int(raw['correct'])==int(raw['breed']==raw['prediction']),'correct flag')
            if raw['prediction']=='abstain':
                check(raw is y and item['method']=='miss','abstention')
                continue
            probs=[float(raw['prob_'+k]) for k in names]
            check(abs(sum(probs)-1)<1e-5 and names[probs.index(max(probs))]==raw['prediction'],'probabilities')
        check((y['prediction']=='abstain')==(item['method']=='miss'),'miss')
        row={k:r[k] for k in key+('sha256',)}
        tag={(1,1):'both_correct',(0,1):'newly_correct',(1,0):'newly_wrong',(0,0):'both_wrong'}
        row.update(baseline=x['prediction'],approach_b=y['prediction'],
                   routed=x['prediction'] if y['prediction']=='abstain' else y['prediction'],
                   experiment23c=z['prediction'],method=item['method'],mask_coverage=item['coverage'],
                   candidates=int(item['rf_count'])+int(item['yolo_count']),
                   outcome=tag[int(x['correct']),int(y['correct'])])
        paired_rows.append(row)
    matched=[r for r in paired_rows if r['method']!='miss']
    metrics={col:scores(paired_rows,col) for col in ['baseline','approach_b','routed','experiment23c']}
    validate(metrics['baseline'],other['best_validation'])
    validate(metrics['approach_b'],ver['best_validation'])
    validate(metrics['experiment23c'],js(context/'verified.json')['best_validation'])
    metrics.update({col+'_matched':scores(matched,col) for col in ['baseline','approach_b']})
    groups=[]
    for g,block in sorted(blocks(paired_rows,'split_group').items()):
        check(len(set(r['breed'] for r in block))==1,'mixed breed group')
        row=dict(split_group=g,breed=block[0]['breed'],images=len(block),**paired(block))
        for k in ['baseline','approach_b','routed','experiment23c']:
            row[k+'_correct']=sum(r['breed']==r[k] for r in block)
            row[k+'_recall']=row[k+'_correct']/len(block)
        groups.append(row)
    check(len(groups)==69,'validation split groups')
    breed_rows=[]
    for label,block in blocks(paired_rows,'breed').items():
        for k in metrics:
            row=dict(breed=label,method=k,**metrics[k]['breeds'][label])
            row['mean_group_recall']=statistics.mean(g[k+'_recall'] for g in groups if g['breed']==label) if k in ('baseline','approach_b','routed','experiment23c') else ''
            breed_rows.append(row)
    decision=dict(status='PASS',run=out.name,baseline=m.REF,context=ref23,validation_groups=len(groups),
                  epochs=ver['epochs'],selected_epoch=ver['best_epoch'],metrics=metrics,
                  paired=paired(paired_rows),paired_matched=paired(matched),
                  paired_by_breed={k:paired(v) for k,v in blocks(paired_rows,'breed').items()},
                  counts=seg['counts'],test_images_used=0,mask_policy=m.RULE,
                  multiple_candidates=sum(r['candidates']>1 for r in paired_rows),
                  bootstrap=dict(iterations=5000,unit='split group within breed',seed=42,
                       delta_percentage_points={k:interval(paired_rows,k) for k in ('approach_b','routed')}))
    return decision,{'paired_predictions.csv':paired_rows,'breed_comparison.csv':breed_rows,
                    'paired_groups.csv':groups,'missing_masks.csv':failures}

def as_bytes(obj):
    if isinstance(obj,dict):
        return (json.dumps(obj,indent=2,allow_nan=False)+'\n').encode()
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(obj[0]) if obj else ['split','breed','animal_id','split_group','relative_path','sha256'])
    writer.writeheader()
    writer.writerows(obj)
    return buf.getvalue().encode('utf8')

if __name__=='__main__':
    os.umask(0o077)
    out=m.project(sys.argv[1])
    decision,csvs=compare(out,m.SPLIT)
    for name,obj in {**csvs,'comparison.json':decision}.items():
        p=out/name
        blob=as_bytes(obj)
        check(p.resolve()==p,name)
        if not p.exists():
            with p.open('xb') as f:
                f.write(blob)
        check(p.read_bytes()==blob,name)
    print('PASS',decision['paired'])
    for k,v in decision['metrics'].items():
        print(k,v['correct'],v['images'],v['macro_f1'],v['accuracy'],v['breeds']['Ongole'])
