"""Replay the three saved heads at their exact batch sizes, and probe local sensitivity."""
from pathlib import Path
import sys, os, time, io, json, hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import probe as z
from probe import root, report, runs, expected, dirs, m, CLASSES, source, torch, np, load_file, Watch, Image

def main():
    assert report.resolve()==report and not (report/'matched_checks.json').exists()
    assert z.js(report/'checks.json')['probe_sha256']==m.sha(Path(z.__file__))
    z.records={k:z.indexed(dirs[k]/'masks.csv') for k in ['tuned','old']}
    allval=[r for r in m.table(m.SPLIT/'manifest.csv') if r['split']=='val']
    assert len(allval)==605
    targets={'Hallikar','Bargur'}
    refs={k:z.indexed(f/'validation_predictions.csv') for k,f in dirs.items()}
    cases=[p for p,r in refs['tuned'].items() if r['breed']=='Hallikar' and r['prediction']=='Bargur']
    assert len(cases)==21
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    z.check_idle()
    net=z.build_model(encoder_dtype=torch.bfloat16,seed=42)
    heads={}
    for k,run in runs.items():
        head=root/'Checkpoints'/run/'best_head.safetensors'
        assert m.sha(head)==expected[k]
        heads[k]=torch.nn.Linear(1024,5)
        heads[k].load_state_dict(load_file(head,device='cpu'),strict=True)
        heads[k].eval().requires_grad_(False)
    output=[]
    tests={}
    inputs={}
    sensitivity=[]
    start=time.monotonic()
    with Watch() as guard,torch.no_grad():
        torch.cuda.set_per_process_memory_fraction(.16,0)
        net=net.cuda().eval()
        heads={k:h.cuda().eval() for k,h in heads.items()}
        for offset in range(0,len(allval),32):
            batch=allval[offset:offset+32]
            test_items=[r for r in batch if r['breed'] in targets]
            if not test_items:continue
            images={r['relative_path']:z.process(r)[1] for r in test_items}
            for p in cases:
                if p in images:inputs[p]=images[p]['tuned']
            for layout in ['whole','old','tuned']:
                valid=[r['relative_path'] for r in batch if refs[layout][r['relative_path']]['prediction']!='abstain']
                # Reproduce original batch sizes, slots and padding. Each sample is encoded independently.
                for kind in (sorted({k for v in images.values() for k in v}) if layout=='tuned' else [layout]):
                    guard.check()
                    x=torch.zeros((len(valid),3,224,224))
                    kept=[]
                    for i,p in enumerate(valid):
                        if p in images and kind in images[p]:
                            x[i]=images[p][kind]
                            kept.append((i,p))
                    if not kept:continue
                    features=net.features(x.cuda())
                    for h,head in heads.items():
                        if layout!='tuned' and h!=layout:continue
                        logits=head(features).cpu()
                        prob=logits.softmax(1)
                        for i,p in kept:
                            q=prob[i].tolist()
                            label=CLASSES[q.index(max(q))]
                            rec=dict(relative_path=p,layout=layout,batch_size=len(valid),head=h,input=kind,prediction=label,
                                     margin_H_minus_B=float(logits[i,2]-logits[i,0]),**{'prob_'+k:v for k,v in zip(CLASSES,q)})
                            if layout==h==kind:
                                ref=refs[h][p]
                                tests[p,h]=dict(disagree=label!=ref['prediction'],
                                      error=max(abs(v-float(ref['prob_'+k])) for v,k in zip(q,CLASSES)))
                            output.append(rec)
        checks={h:dict(n=sum(k==h for p,k in tests),
                       changed=[p for (p,k),r in tests.items() if k==h and r['disagree']],
                       max_probability_difference=max(r['error'] for (p,k),r in tests.items() if k==h)) for h in runs}
        print('Matched replay',checks,flush=True)
        assert all(not x['changed'] for x in checks.values())
        assert [checks[k]['n'] for k in ['whole','old','tuned']]==[153,148,149]
        # Mean-color square occlusion, only over cells situated on or near the animal.
        fill=(torch.tensor(m.RULE['background_rgb'])/255-torch.tensor(source.MEAN))/torch.tensor(source.STD)
        for i,p in enumerate(cases,1):
            x=inputs[p]
            mask_path=dirs['tuned']/'masks'/z.records['tuned'][p]['file']
            with Image.open(mask_path) as mm:
                w,h=mm.size
                side=max(w,h)
                rw,rh=[max(1,(224*v+side//2)//side) for v in [w,h]]
                crop=Image.new('L',(224,224),0)
                crop.paste(mm.resize((rw,rh),Image.Resampling.NEAREST),((224-rw)//2,(224-rh)//2))
                mask=np.asarray(crop)>0
            patches=[]
            for size in [28,42]:
                for l in range(0,225-size,14):
                    for t in range(0,225-size,14):
                        share=float(mask[t:t+size,l:l+size].mean())
                        if share>=.15:
                            patches.append((l,t,size,share))
            for j in range(0,len(patches),31):
                guard.check()
                stack=x.expand(32,-1,-1,-1).clone()
                pack=patches[j:j+31]
                for k,(l,t,size,share) in enumerate(pack,1):
                    stack[k,:,t:t+size,l:l+size]=fill[:,None,None]
                logits=heads['tuned'](net.features(stack.cuda())).cpu()
                margins=logits[:,0]-logits[:,2]
                for k,(l,t,size,share) in enumerate(pack,1):
                    sensitivity.append(dict(relative_path=p,x=l,y=t,size=size,animal_fraction=share,
                                             reference_B_minus_H=float(margins[0]),drop_B_minus_H=float(margins[0]-margins[k]),
                                             occluded=CLASSES[int(logits[k].argmax())]))
            if i%7==0:print('Spatial checks',i,len(sensitivity),flush=True)
        guard.check(poll=True)
        peak=torch.cuda.max_memory_allocated()/2**20
        assert not any(p.grad is not None for p in net.parameters())
    status=dict(replay=checks,held_layout='tuned',masking_cases=len(cases),patches=len(sensitivity),test_images_used=0,
                updated=False,peak_mib=peak,gpu_checks=guard.samples,weights=expected,code=m.sha(Path(__file__).resolve()),
                seconds=time.monotonic()-start)
    for k,data in [('matched.csv',output),('patches.csv',sensitivity),('matched_checks.json',status)]:
        f=report/k
        assert f.resolve()==f
        blob=z.csvdata(data) if isinstance(data,list) else (json.dumps(data,indent=2)+'\n').encode()
        with f.open('xb') as stream:stream.write(blob)
        print(k,len(blob),m.sha(f),flush=True)
if __name__=='__main__':main()
