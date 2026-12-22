import torch
from torch import nn

class Transformer(nn.Module):
    def __init__(self, vocab=256, dim=128, heads=4, layers=4, context=128):
        super().__init__()
        self.context=context
        self.embedding=nn.Embedding(vocab,dim)
        self.position=nn.Embedding(context,dim)
        self.blocks=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,heads,dim*4,batch_first=True,norm_first=True),layers)
        self.output=nn.Linear(dim,vocab)
    def forward(self,x):
        n=x.size(1)
        mask=torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1)
        return self.output(self.blocks(self.embedding(x)+self.position(torch.arange(n,device=x.device)),mask=mask))