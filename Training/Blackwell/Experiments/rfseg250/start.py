from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import *
def launch():
    assert Path.cwd()==R and Path(sys.prefix)==R/'.venv'
    assert sys.argv[1] in ['smoke','fit','verify','score']
    print(check_idle(),flush=True)
    for folder in (O,C):secure(folder).mkdir(exist_ok=True,mode=0o700)
    tmp=secure(R/'.cache'/TAG)
    tmp.mkdir(exist_ok=True,mode=0o700)
    env=dict(os.environ,HOME=str(R/'.cache/seg50'),XDG_CONFIG_HOME=str(R/'.cache/seg50/config'),
             XDG_CACHE_HOME=str(tmp),TMPDIR=str(tmp),TRITON_CACHE_DIR=str(tmp/'triton'),
             TORCHINDUCTOR_CACHE_DIR=str(tmp/'inductor'),CUDA_CACHE_PATH=str(tmp/'cuda'),
             VIRTUAL_ENV=str(V),PATH=str(V/'bin')+':'+os.environ['PATH'],HF_HUB_OFFLINE='1',
             TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',OMP_NUM_THREADS='3',
             HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',RFDETR_NO_TELEMETRY='1',
             NO_ALBUMENTATIONS_UPDATE='1',CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',
             PYTHONHASHSEED='42',WANDB_MODE='disabled')
    log=secure(O/(sys.argv[1]+'-'+datetime.now(timezone.utc).strftime('%H%M%S')+'.log'))
    with log.open('xb') as h:
        proc=subprocess.Popen([str(V/'bin/python'),'-I','-B','-u',str(E/'start.py'),sys.argv[1],'child'],
              cwd=W.parent,stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    print('Started',sys.argv[1],proc.pid,log.name,flush=True)
def run():
    os.nice(8)
    with secure(R/'.tmp/experiment21-benchmark.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_idle()
        with Watch() as guard:
            init()
            if sys.argv[1]=='smoke':
                import torch
                samples=data(guard,fold='train',limit=B)['train']
                net,mc=make()
                print(now(),'pretrained',net.class_embed.weight.shape,flush=True)
                with torch.no_grad():
                    out=net(batch(samples[:2])[0])
                    print('dominant rows',out['pred_logits'].sigmoid().amax(dim=1).topk(3).indices.tolist())
                    assert (out['pred_logits'][:,:,21].sigmoid().amax(1)>.25).all()
                del out
                crit,opt=adapt(net,mc)
                print(now(),'adapted',sum(p.numel() for p in net.parameters() if p.requires_grad),flush=True)
                w=net.class_embed.weight[0].detach().clone()
                for i in range(3):
                    guard.check()
                    t=time.time()
                    loss=step(net,crit,opt,samples,.1)
                    print(now(),'step',i,loss,'seconds',round(time.time()-t,3),'MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
                assert not torch.equal(w,net.class_embed.weight[0])
                print('PASS smoke. No model files saved.')
            else:
                import fit
                getattr(fit,sys.argv[1])(guard)
            guard.check(poll=True)
            print(now(),'COMPLETE',sys.argv[1],guard.samples,flush=True)
if __name__=='__main__':
    if len(sys.argv)==2:launch()
    elif sys.argv[2:]==['child']:run()
    else:raise ValueError()
