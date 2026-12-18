import torch
from torch.nn import functional as F
from sae_training.topk import TopKSAE as GlobalTopK
class TopKSAE(GlobalTopK):


    def __init__(self,d=4096,width=16384,k=64):
        super().__init__(d,width,k)
        self.register_buffer('raw_mean',torch.zeros(d))
    @staticmethod
    def preprocess(x):
        x=x.float();mu=x.mean(-1,keepdim=True)
        sigma=x.std(-1,keepdim=True)+1e-5
        return (x-mu)/sigma,mu,sigma
    @torch.no_grad()
    def initialize(self,x):
        u,mu,sigma=self.preprocess(x)
        self.scale.fill_(1.)
        self.center.copy_(u.mean(0));self.raw_mean.copy_(x.float().mean(0))
    def pre_normalized(self,u):return F.linear(u-self.center,self.encoder,self.bias)
    def encode(self,x):
        u,mu,sigma=self.preprocess(x)
        return self.sparse(self.pre_normalized(u),self.k)*sigma
    def decode(self,z,reference):
        _,mu,sigma=self.preprocess(reference)
        return z@self.decoder+self.center*sigma+mu
    def forward(self,x):return self.decode(self.encode(x),x)
    def loss(self,x):
        u,mu,sigma=self.preprocess(x)
        pre=self.pre_normalized(u);z=self.sparse(pre,self.k)
        rec=z@self.decoder+self.center
        mse=(rec.float()-u).square().mean()
        with torch.no_grad():
            c=(z>0).sum(0);self.firing_count.add_(c)
            self.inactive_tokens.add_(len(x));self.inactive_tokens.masked_fill_(c>0,0)
        dead=self.inactive_tokens>1_000_000;aux=mse.new_zeros(())
        if dead.any():
            az=self.sparse(pre.masked_fill(~dead,float('-inf')),min(512,int(dead.sum())))
            aux=(az@self.decoder-(u-rec).detach()).float().square().mean()
        return mse+aux/32,{'mse_normalized':float(mse.detach()),'aux':float(aux.detach()),'l0':float((z>0).sum(-1).float().mean())}
