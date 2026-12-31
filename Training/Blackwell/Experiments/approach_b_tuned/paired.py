"""Paired validation results with the original automatic segmentation and the complete photo."""
from pathlib import Path
import sys, json
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compare as c
import mask_io as m
from mask_audit import paths,save

def run(tag):
    old,new=paths(tag)
    e21=m.ROOT/'Results'/m.REF
    labels=['baseline','original','tuned']
    v=c.js(new/'verified.json')
    assert v['status']=='PASS' and v['best_replayed'] and v['backbone_frozen'] and not v['competing_job_detected']
    assert all(m.sha(m.ROOT/'Checkpoints'/tag/key)==value for key,value in v['checkpoints'].items())
    cfg=c.js(new/'settings.json')
    for ref in (old,e21):
        vr=c.js(ref/'verified.json')
        assert vr['initial_head_sha256']==v['initial_head_sha256']
        assert vr['test_images_used']==v['test_images_used']==0
        rc=c.js(ref/'settings.json')
        for k in ['seed','loader','model','loss','optimizer','schedule','early_stopping','checkpoint']:
            assert cfg[k]==rc[k],k
    assert c.js(new/'mask_checks.json')['mask_pairs_sha256']==m.sha(new/'mask_pairs.csv')
    pairs=[p for p in m.table(new/'mask_pairs.csv') if p['split']=='val']
    data=[]
    preds=[m.table(f/'validation_predictions.csv') for f in (e21,old,new)]
    for x,y,p,b1,b2,b3 in zip(m.table(old/'paired_predictions.csv'),m.table(new/'paired_predictions.csv'),pairs,*preds,strict=True):
        row={k:x[k] for k in c.key+('sha256','baseline')}
        assert all(x[k]==y[k] for k in row) and all(p[k]==row[k] for k in ('relative_path','sha256','breed','split_group'))
        assert all(z[k]==row[k] for z in (b1,b2,b3) for k in c.key)
        row.update(original=x['approach_b'],tuned=y['approach_b'],original_method=x['method'],tuned_method=y['method'],
                   original_candidates=int(x['candidates']),tuned_candidates=int(y['candidates']),mask_agreement=p['agreement'])
        for k,z in zip(labels,[b1,b2,b3],strict=True):
            assert z['prediction']==row[k] and int(z['correct'])==(row[k]==row['breed'])
        assert p['original_method']==x['method'] and p['tuned_method']==y['method']
        before,after=(row['breed']==row[k] for k in labels[1:])
        row['outcome']={(True,True):'both_correct',(False,True):'newly_correct',(True,False):'newly_wrong',(False,False):'both_wrong'}[before,after]
        data.append(row)
    assert len(data)==len(set(x['sha256'] for x in data))==605
    met={k:c.scores(data,k) for k in labels}
    for k,f in zip(labels,(e21,old,new),strict=True):
        c.validate(met[k],c.js(f/'verified.json')['best_validation'])
    for k,f in [('original',old),('tuned',new)]:
        res=c.js(f/'comparison.json')
        assert res['status']=='PASS'
        c.validate(met[k],res['metrics']['approach_b'])
    def stats(rows):
        return dict(n=len(rows),**c.paired(rows),**{k:sum(r[k]==r['breed'] for r in rows) for k in labels})
    def delta(rows):
        s=stats(rows)
        return s['tuned']-s['original']
    groups=[dict(breed=rows[0]['breed'],split_group=name,change=delta(rows),**stats(rows)) for name,rows in c.blocks(data,'split_group').items()]
    assert len(groups)==69
    sub={
        'covered_by_both':[r for r in data if 'abstain' not in [r['original'],r['tuned']]],
        'recovered':[r for r in data if r['original']=='abstain' and r['tuned']!='abstain'],
        'lost_coverage':[r for r in data if r['original']!='abstain' and r['tuned']=='abstain'],
        'both_abstained':[r for r in data if r['original']==r['tuned']=='abstain'],
        'multiple_tuned':[r for r in data if r['tuned_candidates']>1],
        'both_mask_overlap_below_half':[r for r in data if r['mask_agreement']!='' and float(r['mask_agreement'])<.5]}
    assert sum(delta(sub[k]) for k in list(sub)[:4])==delta(data)
    calc={k:stats(rows) for k,rows in sub.items()}
    bybreed={k:stats(rows) for k,rows in c.blocks(data,'breed').items()}
    breedtable=[dict(breed=name,run=k,**met[k]['breeds'][name]) for name in c.names for k in labels]
    intervals={k:c.interval([dict(r,baseline=r[k]) for r in data],'tuned') for k in ['original','baseline']}
    summary=dict(status='PASS',run=tag,original_run=m.ORIGINAL_B,baseline=m.REF,seed=42,
             test_images_used=0,split_groups=len(groups),best_epoch=v['best_epoch'],epochs=v['epochs'],updates=v['updates'],
             metrics=met,paired=stats(data),by_breed=bybreed,subsets=calc,
             bootstrap_95_pp=intervals,bootstrap_method='5000 paired draws of split groups within breed, seed 42',
             masks={k:c.js(f/'segmentation.json')['counts'] for k,f in [('original',old),('tuned',new)]},
             groups_by_change=dict(Counter('better' if r['change']>0 else 'worse' if r['change']<0 else 'same' for r in groups)),
             checkpoint_hashes=v['checkpoints'],segmenter_sha256=m.TUNED_SHA)
    save(new/'three_way_predictions.csv',data)
    save(new/'three_way_groups.csv',groups)
    save(new/'three_way_breeds.csv',breedtable)
    save(new/'audit.json',summary)
    print(summary['paired'],summary['groups_by_change'],intervals)
    for k,rows in calc.items():print(k,rows)
    print(bybreed)
    for k in labels:
        print(k,met[k]['accuracy'],met[k]['macro_f1'])
    print('Groups',[(r['split_group'],r['change']) for r in groups if r['change']])

if __name__=='__main__':
    run(sys.argv[1])
