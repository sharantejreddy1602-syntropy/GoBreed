"""Independent CPU verification of settings, sampling, checkpoints and validation outcomes."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,io,sys,math,json,hashlib,statistics as st,re
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
assert ROOT==Path('C:/GoBreed/Training/Blackwell') and HERE==ROOT/'Experiments/experiment25'
AB=ROOT/'Experiments/approach_b_tuned'
E22=ROOT/'Experiments/experiment22'
sys.path[:0]=[str(HERE),str(AB),str(E22)]
import compare as c
import mask_io as m
from augmentation_parameters import draw,KEYS
R=ROOT/'Results'
SPLIT=ROOT.parents[1]/'Working Split'
FULL=R/c.ref23
A=R/'experiment24a-s42-20261230T072518Z'
B=R/'experiment24b-s42-20261230T072518Z'
REF=A
SEG=R/'approach-b-tuned-s42-20261229T204039Z'
E21=R/m.REF
AUG=R/'experiment22-s42-20261227T053056Z'
table=m.table
sha=m.sha
js=c.js
names=c.names
recipe=js(REF/'settings.json')
assert sha(REF/'settings.json')=='6fdf76ffecf02a591d32887ce76b142b38a023a7ca72a34785a86ab2c1d6850d'
assert sha(E22/'augmentation_parameters.py')=='497e0ef1542deaa1c79d47daf425860f4e4ec77436a7837415fd4bfff89e9957'
assert sha(SPLIT/'manifest.csv')==recipe['data']['manifest_sha256']
assert sha(SEG/'masks.csv')==js(SEG/'segmentation.json')['masks_sha256']
processed=ROOT.parent/'working/processed.csv'
assert sha(processed)==recipe['baseline']['processed_index_sha256']
tr=[s for s in table(processed) if s['split']=='train']
mf=[r for r in table(SPLIT/'manifest.csv') if r['split'] in ('train','val')]
train=[r for r in mf if r['split']=='train']
val=[r for r in mf if r['split']=='val']
train_masks,vm=({r['sha256']:r for r in table(SEG/'masks.csv') if r['split']==k} for k in ('train','val'))
assert len(tr)==len(train_masks)==len(train)==2928 and len(val)==len(vm)==605
for r,t in zip(train,tr,strict=True):
    assert r['sha256']==t['source_sha256'] and train_masks[r['sha256']]['relative_path']==t['relative_path']==r['relative_path']
for k in ('animal_id','split_group','keep_together','sha256','canonical_sha256','pixel_sha256'):
    assert not ({r[k] for r in train if r[k]}&{r[k] for r in val if r[k]})
assert len({r['split_group'] for r in val})==69 and len({r['split_group'] for r in train})==265

def save(folder,name,data):
    path=folder/name
    assert path.parent==folder and path.resolve()==path and folder.parent==R and folder.name.startswith('experiment25')
    if isinstance(data,str):data=data.encode('utf-8')
    if isinstance(data,(dict,list)):data=c.as_bytes(data)
    if not path.exists():
        with path.open('xb') as f:f.write(data)
    assert path.read_bytes()==data,path

def sha_bytes(data):return hashlib.sha256(data).hexdigest()

def predictions(directory,view,truth):
    rows=table(directory/'validation_predictions.csv')
    assert len(rows)==605
    labels=[]
    for r,v in zip(rows,val,strict=True):
        assert all(r[k]==v[k] for k in c.key)
        if 'sha256' in r:assert r['sha256']==v['sha256']
        expected=vm[v['sha256']]['method'] if view=='masked' else 'original'
        if 'method' in r:assert r['method']==expected
        if expected=='miss':
            assert r['prediction']=='abstain' and not any(r['prob_'+k] for k in names)
        else:
            p=[float(r['prob_'+k]) for k in names]
            assert min(p)>=0 and max(p)<=1 and abs(sum(p)-1)<1e-5 and names[p.index(max(p))]==r['prediction']
        assert int(r['correct'])==int(r['prediction']==v['breed'])
        labels.append(r['prediction'])
    stats=c.scores(rows,'prediction')
    c.validate(stats,truth)
    return stats,labels

def sampler(epoch,is_a,metric):
    flags=bytearray()
    views=bytearray()
    ops=Counter()
    bybreed={b:Counter() for b in names}
    omitted=0
    for row,record in zip(train,tr,strict=True):
        h=row['sha256']
        present=train_masks[h]['method']!='miss'
        # 24.a and 25 use every available selected mask.
        use=1 if present else 2
        views.append(use)
        bybreed[row['breed']][use]+=1
        if use==2:
            flags.append(0)
            continue
        active=draw(recipe,record,epoch)['active']
        ops.update(active)
        flags.append(sum(1<<i for i,name in enumerate(KEYS) if name in active))
    assert sha_bytes(views)==metric['view_sha256'] and sha_bytes(flags)==metric['draw_sha256']
    assert dict(ops)==metric['operations'] and sum(bool(x) for x in flags)==metric['augmented']
    assert (views.count(1),views.count(0),views.count(2))==(metric['masked'],metric['original'],metric['abstained'])
    return dict(epoch=epoch,masked=views.count(1),original=views.count(0),skipped=views.count(2),fallback_to_original=omitted,
                augmented=metric['augmented'],**dict(sorted(ops.items())),**{b+'_masked':bybreed[b][1] for b in names},
                weighted_loss=metric['weighted_loss'],train_loss=metric['loss'])

def audit(run):
    assert re.fullmatch(r'experiment25-s42-\d{8}T\d{6}Z',run)
    is_a=True
    folder=R/run
    assert folder.resolve()==folder
    primary='masked' if is_a else 'original'
    secondary='original' if is_a else 'masked'
    cfg=js(folder/'settings.json')
    v=js(folder/'verified.json')
    log=js(folder/'epochs.json')
    start=js(folder/'start.json')
    assert start['settings_sha256']==sha(folder/'settings.json') and start['run']==run==v['run']
    for f,s in start['code'].items():assert sha(HERE/f)==s
    for f,s in js(ROOT/'Transfers'/run/'received.json').items():
        p=ROOT/f
        assert p.resolve()==p and p.is_relative_to(ROOT) and sha(p)==s
    assert cfg['reference']==REF.name and cfg['mask_run']==SEG.name and cfg['data']['mask_index_sha256']==sha(SEG/'masks.csv')
    assert cfg['data']['validation_view']==primary and not cfg['data']['test_access']
    assert cfg['data']['training_view']==('masked' if is_a else 'mixed') and cfg['data']['classes']==names
    import copy
    reference=copy.deepcopy(recipe)
    reference.update(experiment='25',name='Masked animal crop with 10% margins',reference=REF.name)
    from crop25 import RULE
    reference['data'].update(geometry='selected mask bounding box + 10% per side, bicubic fit, centered padding',crop=RULE)
    assert cfg==reference and cfg['data']['crop']['margin_per_side']==.10
    for k in ('model','optimizer','schedule','early_stopping','checkpoint','loader','weighting','seed','loss'):
        assert cfg[k]==recipe[k],k
    assert all(cfg['augmentation'][k]==val for k,val in recipe['augmentation'].items() if k not in ('no_op','validation'))
    assert cfg['weighting']['power']==.75 and cfg['seed']==42
    assert v['status']=='PASS' and v['best_replayed'] and v['backbone_frozen'] and not v['competing_job_detected']
    assert v['initial_head_sha256']==js(REF/'verified.json')['initial_head_sha256']==start['head_start_sha256']
    assert v['initial_head_sha256']!=v['best_head_sha256']
    assert all(sha(ROOT/'Checkpoints'/run/k)==s for k,s in v['checkpoints'].items())
    assert v['test_images_used']==start['test_images_used']==0 and v['validation_groups']==69
    assert len(log)==v['epochs'] and 10<=len(log)<=30 and v['updates']==92*len(log)
    best=None
    top=-1
    samples=[]
    for i,t in enumerate(log,1):
        a=t['train'];b=t['val']
        assert t['updates']==92*i and t['epoch']==i and a['batches']==92 and b['batches']==19
        assert abs(t['lr']-(.00001+.00099*(1+math.cos(math.pi*(i-1)/29))/2))<1e-12
        for stage,n,lost in [(a,2928,9 if is_a else 0),(b,605,6 if is_a else 0)]:
            assert stage['images']==n and stage['classified']==n-lost and stage['abstained']==lost
            assert math.isfinite(stage['loss']) and sum(map(sum,stage['confusion_matrix']))==n
            assert stage['masked']+stage['original']==n-lost
        samples.append(sampler(i,is_a,a))
        assert b['masked']==(599 if is_a else 0)
        key=(b['macro_f1'],-b['loss'],-i)
        save_best=best is None or key>best
        if save_best:best=key
        if key[0]>top:top,peak=key[0],i
        stop=i>=10 and i-peak>=7
        assert t['patience']==i-peak and t['best_epoch']==-best[-1] and t['improved']==save_best and t['stop']==stop
        assert not stop or i==len(log)
    assert (stop or len(log)==30) and -best[-1]==v['best_epoch'] and v['reason']==('early_stopping' if stop else 'maximum_epochs')
    assert v['primary_view']==primary and v['alternate_view']==secondary
    refhist=js(REF/'epochs.json')
    for x,y in zip(log,refhist):
        assert x['epoch']==y['epoch'] and x['lr']==y['lr']
        assert all(x['train'][k]==y['train'][k] for k in ('draw_sha256','view_sha256','order_sha256','operations','augmented'))
    pre=js(folder/'preflight.json')
    assert pre['status']=='PASS' and pre['all_mask_pixels_retained'] and pre['test_images_used']==0
    assert sha(folder/'crop_index.csv')==pre['index_sha256']==v['crop_index_sha256']
    independent={r['sha256']:r for r in table(HERE/'geometry_check.csv')}
    actual={r['sha256']:r for r in table(folder/'crop_index.csv')}
    assert len(actual)==len(independent)==3518 and set(actual)==set(independent)
    for k,x in independent.items():
        y=actual[k]
        assert all(y[n]==val for n,val in x.items()),k
    for x in mf:
        item=(train_masks if x['split']=='train' else vm)[x['sha256']]
        assert (x['sha256'] not in actual)==(item['method']=='miss')
        if x['sha256'] in actual:
            y=actual[x['sha256']]
            assert y['mask_sha256']==item['mask_sha256'] and y['pixels']==item['pixels'] and y['method']==item['method']
    main,_=predictions(folder,primary,v['best_validation'])
    uncropped,_=predictions(folder/'uncropped','masked',v['uncropped_validation'])
    alt,_=predictions(folder/'alternate',secondary,v['alternate_validation'])
    c.validate(main,log[v['best_epoch']-1]['val'])
    total={k:sum(x[k] for x in samples) for k in ['masked','original','skipped','fallback_to_original','augmented',*KEYS]}
    total['masked_fraction']=total['masked']/(total['masked']+total['original'])
    assert total['masked_fraction']==1 if is_a else .47<total['masked_fraction']<.53
    save(folder,'input_history.csv',samples)
    result=dict(run=run,status='PASS',primary=primary,secondary=secondary,best_epoch=v['best_epoch'],epochs=v['epochs'],updates=v['updates'],
        stopping=v['reason'],view_totals=total,primary_metrics=main,secondary_metrics=alt,split_counts=dict(train=2928,val=605),
        training_groups=265,validation_groups=69,overlapping_groups=0,test_images_used=0,checkpoints=v['checkpoints'],
        replay_passed=True,verified_augmentation_draws=True,verified_view_draws=True)
    result.update(identical_source_masks=True,independent_crop_checks=len(actual),matched_epochs=min(len(log),len(refhist)),
                  uncropped=uncropped,preflight=pre,hyperparameters_match_24a=True)
    save(folder,'audit.json',result)
    print('Verified',run,len(log),'epochs. Selected epoch',v['best_epoch'],main['correct'],main['macro_f1'],main['accuracy'])
    print(total)
    return result

if __name__=='__main__':
    for run in sys.argv[1:]:audit(run)
