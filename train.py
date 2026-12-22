import argparse, pathlib, torch
from model import Transformer
p=argparse.ArgumentParser()
p.add_argument('dataset')
p.add_argument('--steps',type=int,default=100)
p.add_argument('--output',default='checkpoint.pt')
a=p.parse_args()
data=torch.tensor(list(pathlib.Path(a.dataset).read_bytes()),dtype=torch.long)
if len(data)<130: raise ValueError('Dataset demasiado pequeño')
device='cuda' if torch.cuda.is_available() else 'cpu'
model=Transformer().to(device)
opt=torch.optim.AdamW(model.parameters(),lr=0.0003)
for step in range(a.steps):
    i=torch.randint(0,len(data)-129,(4,))
    x=torch.stack([data[j:j+128] for j in i]).to(device)
    y=torch.stack([data[j+1:j+129] for j in i]).to(device)
    opt.zero_grad()
    loss=torch.nn.functional.cross_entropy(model(x).reshape(-1,256),y.reshape(-1))
    loss.backward()
    opt.step()
    print(f'{step+1}/{a.steps} loss={loss.item():.5f} device={device}',flush=True)
    if (step+1)%50==0 or step+1==a.steps:
        tmp=a.output+'.tmp'
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step+1),tmp)
        pathlib.Path(tmp).replace(a.output)