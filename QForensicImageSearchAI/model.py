import torch
from torch import nn
import torch.nn.functional as F

class Quantum(nn.Module):
    """Exact differentiable batched state-vector simulator, little-endian wires."""
    def __init__(self,n=16,layers=4):
        super().__init__(); self.n=n; self.layers=layers
        self.theta=nn.Parameter(torch.randn(layers,n,2)*.1); self.alpha=nn.Parameter(torch.ones(2,n))
        ids=torch.arange(2**n); signs=torch.stack([1-2*((ids>>j)&1) for j in range(n)]).float()
        self.register_buffer('obs',torch.cat([signs,signs*signs.roll(-1,0),signs*signs.roll(-2,0)]))
        for d in (1,2):
            for j in range(n): self.register_buffer(f'p{d}_{j}',ids^(((ids>>j)&1)<<((j+d)%n)))
    def gate(self,s,j,a,z=False):
        b=s.shape[0]; v=s.reshape(b,-1,2,2**j); x,y=v.unbind(2)
        a=a.reshape(-1,1,1)/2
        if z: x,y=x*torch.exp(-1j*a),y*torch.exp(1j*a)
        else: c,t=a.cos(),a.sin(); x,y=c*x-t*y,t*x+c*y
        return torch.stack([x,y],2).reshape(b,-1)
    def forward(self,x,shots=0,readout_error=0.):
        x=x.float().reshape(-1,2,self.n); s=torch.zeros(x.shape[0],2**self.n,device=x.device,dtype=torch.complex64); s[:,0]=1
        for l in range(self.layers):
            if l in (0,self.layers//2):
                k=int(l!=0)
                for j in range(self.n): s=self.gate(s,j,x[:,k,j]*self.alpha[k,j])
            for j in range(self.n):
                s=self.gate(s,j,self.theta[l,j,0],True); s=self.gate(s,j,self.theta[l,j,1])
            d=1+l%2
            for j in range(self.n):
                if d%self.n: s=s[:,getattr(self,f'p{d}_{j}')]
        p=s.abs().square()
        if shots:
            ids=torch.multinomial(p,shots,replacement=True); bits=(ids[...,None]>>torch.arange(self.n,device=x.device))&1
            if readout_error: bits=bits^(torch.rand(bits.shape,device=x.device)<readout_error).long()
            z=1-2*bits.float(); return torch.cat([z,z*z.roll(-1,-1),z*z.roll(-2,-1)],-1).mean(1)
        return p@self.obs.T

class Model(nn.Module):
    def __init__(self,n=16,layers=4,tiny=False,pretrained=True,variant='full'):
        super().__init__(); self.tiny=tiny; self.variant=variant
        if tiny:
            self.cnn=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,32,3,stride=2,padding=1),nn.ReLU()); self.vit=None; d=32
        else:
            import torchvision.models as tv
            import timm
            r=tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None); self.cnn=nn.Sequential(*list(r.children())[:-2]); self.vit=timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k',pretrained=pretrained,num_classes=0); d=2816
        self.att=nn.Sequential(nn.Linear(d,max(2,d//16)),nn.ReLU(),nn.Linear(max(2,d//16),d),nn.Sigmoid()); self.latent=nn.Linear(d,256); self.interface=nn.Linear(256,2*n)
        self.quantum=Quantum(n,layers) if variant not in ('classical','mlp') else nn.Sequential(nn.Linear(2*n, max(2,n//2)),nn.Tanh(),nn.Linear(max(2,n//2),3*n))
        self.qproj=nn.Linear(3*n,256); self.cproj=nn.Linear(256,256); self.score=nn.Linear(256,1); self.fuse=nn.Linear(256,256)
    def forward(self,x,shots=0,readout_error=0.):
        fmap=self.cnn(x); c=fmap.mean((2,3)); self.feature_map=fmap
        if self.vit is not None: c=torch.cat([c,self.vit(x)],1)
        if self.variant!='no_attention': c=c*self.att(c)
        c=F.normalize(self.latent(c)); a=torch.pi*torch.tanh(self.interface(c)); q=self.quantum(a,shots,readout_error) if isinstance(self.quantum,Quantum) else self.quantum(a)
        hc=self.cproj(c); hq=self.qproj(F.normalize(q)); w=torch.softmax(torch.cat([self.score(hc),self.score(hq)],1),1)
        if self.variant=='fixed_fusion': w=torch.ones_like(w)/2
        h=hc if self.variant=='classical' else w[:,0:1]*hc+w[:,1:]*hq
        e=F.normalize(torch.tanh(self.fuse(h))+hc); return e,q,w
