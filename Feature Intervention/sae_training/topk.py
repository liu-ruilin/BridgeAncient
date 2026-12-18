import torch,math
from torch import nn
from torch.nn import functional as F
class TopKSAE(nn.Module):


    def __init__(self,d=4096,width=16384,k=64):
        super().__init__();self.d=d;self.width=width;self.k=k
        self.encoder=nn.Parameter(F.normalize(torch.randn(width,d),dim=1))
        self.decoder=nn.Parameter(self.encoder.detach().clone())
        self.bias=nn.Parameter(torch.zeros(width));self.center=nn.Parameter(torch.zeros(d))
        self.register_buffer('scale',torch.tensor(1.))
        self.register_buffer('inactive_tokens',torch.zeros(width,dtype=torch.long))
        self.register_buffer('firing_count',torch.zeros(width,dtype=torch.long))
    @torch.no_grad()
    def initialize(self,x):
        self.scale.copy_(1/x.float().square().mean().sqrt().clamp_min(1e-6))
        self.center.copy_((x.float()*self.scale).mean(0))
    def pre(self,x):return F.linear(x*self.scale-self.center,self.encoder,self.bias)
    def sparse(self,pre,k):
        val,idx=pre.topk(k,dim=-1);val=val.relu()
        return torch.zeros_like(pre).scatter(-1,idx,val)
    def encode(self,x):return self.sparse(self.pre(x),self.k)
    def decode(self,z):return (z@self.decoder+self.center)/self.scale
    def forward(self,x):return self.decode(self.encode(x))
    def loss(self,x):
        xs=x*self.scale;pre=self.pre(x);z=self.sparse(pre,self.k)
        rec=z@self.decoder+self.center
        mse=(rec.float()-xs.float()).square().mean()
        with torch.no_grad():
            c=(z>0).sum(0);self.firing_count.add_(c)
            self.inactive_tokens.add_(len(x));self.inactive_tokens.masked_fill_(c>0,0)
        dead=self.inactive_tokens>1_000_000
        aux=mse.new_zeros(())
        if dead.any():
            k=min(512,int(dead.sum()))
            az=self.sparse(pre.masked_fill(~dead,float('-inf')),k)
            residual=(xs-rec).detach()
            aux=(az@self.decoder-residual).float().square().mean()
        return mse+aux/32,{'mse':float(mse.detach()),'aux':float(aux.detach()),'l0':float((z>0).sum(-1).float().mean())}
    @torch.no_grad()
    def project_grad(self):
        g=self.decoder.grad
        if g is not None:g.sub_((g*self.decoder).sum(1,keepdim=True)*self.decoder)
    @torch.no_grad()
    def normalize(self):self.decoder.div_(self.decoder.norm(dim=1,keepdim=True).clamp_min(1e-8))
