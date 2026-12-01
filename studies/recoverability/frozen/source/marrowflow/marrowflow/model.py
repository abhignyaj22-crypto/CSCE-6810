import torch
from torch import nn
from torch.nn import functional as F
from torch.func import jvp

from .geometry import SpatialEncoder, ContrastiveAlignment


def alr(counts):
    return (counts[:,:-1]+.5).log()-(counts[:,-1:]+.5).log()


def probabilities(z):
    return torch.cat([z,torch.zeros_like(z[:,:1])],1).softmax(1)


def count_loss(logits, counts):
    depth = counts.sum(1); valid = depth>0
    if not valid.any():
        raise ValueError('No measured target')
    return -(counts[valid]*logits[valid].clamp_min(1e-9).log()).sum(1).div(depth[valid]).mean()


class MeanVelocity(nn.Module):
    def __init__(self,width,k):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width+2*k+2,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,k))

    def forward(self,z,r,t,context,graph):
        times = torch.stack([r,t]).expand(len(z),2)
        return self.net(torch.cat([z,graph.diffuse(z),times,context],1))

    def loss(self,data,context,graph,valid,instantaneous=False):
        # Missing sites participate only as independent latent noise, not fabricated observations.
        noise = torch.randn_like(data)
        data = torch.where(valid[:,None],data,noise)
        r,t = torch.rand(2,device=data.device).sort().values.unbind()
        if instantaneous or torch.rand((),device=data.device)<.25:
            r=t
        z=(1-t)*data+t*noise; v=noise-data
        fn=lambda z,r,t:self(z,r,t,context,graph)
        if instantaneous:
            return (fn(z,t,t)[valid]-v[valid]).square().mean()
        u,du=jvp(fn,(z,r,t),(v,torch.zeros_like(r),torch.ones_like(t)))
        target=(v-(t-r)*du).detach()
        return (u[valid]-target[valid]).square().mean()

    def sample(self,noise,context,graph):
        return noise-self(noise,noise.new_zeros(()),noise.new_ones(()),context,graph)


class MarrowModel(nn.Module):
    def __init__(self,width,k,view='joint',alignment=0.,flow=0.,coarse=.25, gaussian=0., instantaneous=False):
        super().__init__()
        self.encoder=SpatialEncoder(width,view)
        self.mean=nn.Linear(width,k)
        self.depth=nn.Linear(width,1)
        self.align=ContrastiveAlignment(width,k)
        self.velocity=MeanVelocity(width,k)
        self.log_scale=nn.Linear(width,k)
        self.gaussian_weight,self.instantaneous=gaussian,instantaneous
        self.alignment_weight,self.flow_weight,self.coarse_weight=alignment,flow,coarse

    def encode(self,patches,graph):
        h=self.encoder(patches,graph)
        return h,self.mean(h),F.softplus(self.depth(h))+1e-3

    def loss(self,patches,graph,counts):
        h,z,depth=self.encode(patches,graph)
        valid=counts.sum(1)>0
        p=probabilities(z)
        coarse_counts=graph.pool(counts)
        # Coarse supervision excludes parents with any unmeasured child.
        d=depth.pow(3)
        coarse_p=graph.pool(p*d)/graph.pool(d).clamp_min(1e-9)
        local=count_loss(p,counts)
        complete=graph.pool((~valid).float()[:,None])[:,0]==0
        coarse=count_loss(coarse_p[complete],coarse_counts[complete]) if complete.any() else local*0
        depth_loss=F.smooth_l1_loss(depth[valid].log(),counts[valid].sum(1,keepdim=True).log()/3)
        a=self.align(h,alr(counts),valid) if self.alignment_weight else local*0
        # Fit distribution of residual ALR after deterministic predictor; no RNA at inference.
        f=self.velocity.loss(alr(counts)-z.detach(),h,graph,valid,self.instantaneous) if self.flow_weight else local*0
        sigma=self.log_scale(h[valid]).clamp(-4,3)
        residual=alr(counts[valid])-z[valid].detach()
        gaussian=(.5*(residual/torch.exp(sigma)).square()+sigma).mean() if self.gaussian_weight else local*0
        loss=local+self.coarse_weight*coarse+.05*depth_loss+self.alignment_weight*a+self.flow_weight*f+self.gaussian_weight*gaussian
        return loss,dict(local=float(local.detach()),coarse=float(coarse.detach()),align=float(a.detach()),flow=float(f.detach()),gaussian=float(gaussian.detach()))

    @torch.no_grad()
    def predict(self,patches,graph,samples,generator):
        h,z,depth=self.encode(patches,graph)
        depth=depth.pow(3)
        p=probabilities(z)
        if self.flow_weight:
            draws=[]
            for _ in range(samples):
                noise=torch.randn(z.shape,device=z.device,generator=generator)
                if self.instantaneous:
                    for i in range(16,0,-1):
                        t=z.new_tensor(i/16)
                        noise=noise-self.velocity(noise,t,t,h,graph)/16
                    residual=noise
                else:
                    residual=self.velocity.sample(noise,h,graph)
                draws.append(probabilities(z+residual))
            p=torch.stack(draws)
        elif self.gaussian_weight:
            sigma=self.log_scale(h).clamp(-4,3).exp()
            p=torch.stack([probabilities(z+sigma*torch.randn(z.shape,device=z.device,generator=generator)) for _ in range(samples)])
        else:
            p=p[None]
        coarse=torch.stack([graph.pool(v*depth)/graph.pool(depth).clamp_min(1e-9) for v in p])
        return p,coarse
