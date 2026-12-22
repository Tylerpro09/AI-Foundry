import argparse, hashlib, pathlib, time, json, random
import torch
from config import ModelConfig, hardware
from dataclasses import asdict

def main():
    p=argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('--steps',type=int,default=100)
    for k,v in [('dim',128),('heads',4),('layers',4),('context',128),('batch',4)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--precision',choices=['auto','fp32','fp16','bf16'],default='auto')
    p.add_argument('--output',default='run.pt')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    cfg=ModelConfig(dim=a.dim,heads=a.heads,layers=a.layers,context=a.context)
    raw=pathlib.Path(a.dataset).read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    data=torch.tensor(list(raw),dtype=torch.long)
    if len(data)<=a.context: raise ValueError('Dataset demasiado corto')
    hw=hardware(); device=hw['device']
    precision=hw['precision'] if a.precision=='auto' else a.precision
    if device=='cpu': precision='fp32'
    dtype=torch.bfloat16 if precision=='bf16' else torch.float16
    model=cfg.build().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=precision=='fp16')
    path=pathlib.Path(a.output)
    start=0
    if a.resume:
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['config']!=asdict(cfg) or state['dataset']!=digest or state['precision']!=precision or state['batch']!=a.batch: raise ValueError('Configuración incompatible con checkpoint')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['rng'])
        if device=='cuda' and state['cuda_rng']: torch.cuda.set_rng_state_all(state['cuda_rng'])
        start=state['step']
    elif path.exists(): raise FileExistsError(path)
    def save(step):
        tmp=path.with_suffix(path.suffix+'.tmp')
        torch.save(dict(config=asdict(cfg),dataset=digest,precision=precision,batch=a.batch,model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),step=step,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else []),tmp)
        tmp.replace(path)
    for step in range(start,a.steps):
        t=time.perf_counter()
        i=torch.randint(0,len(data)-a.context,(a.batch,))
        x=torch.stack([data[j:j+a.context] for j in i]).to(device)
        y=torch.stack([data[j+1:j+a.context+1] for j in i]).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,dtype=dtype,enabled=precision!='fp32'):
            loss=torch.nn.functional.cross_entropy(model(x).reshape(-1,256),y.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        scaler.step(opt); scaler.update()
        print(json.dumps(dict(step=step+1,total=a.steps,loss=loss.item(),gradient_norm=norm.item(),tokens_per_second=a.batch*a.context/max(time.perf_counter()-t,1e-9),device=device,precision=precision,vram=torch.cuda.memory_allocated() if device=='cuda' else 0)),flush=True)
        pause=pathlib.Path(str(path)+'.pause')
        if (step+1)%25==0 or step+1==a.steps or pause.exists(): save(step+1)
        if pause.exists():
            pause.unlink()
            print('PAUSED',flush=True)
            return
if __name__=='__main__': main()