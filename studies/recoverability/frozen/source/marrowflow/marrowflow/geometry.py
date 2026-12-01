import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TissueGraph:
    def __init__(self, grid, device='cpu'):
        lookup = {tuple(g): i for i, g in enumerate(grid)}
        neighbors = [[lookup.get((x+dx,y+dy), i) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1))] for i,(x,y) in enumerate(grid)]
        self.neighbors = torch.as_tensor(neighbors, dtype=torch.long, device=device)
        ids = torch.arange(len(grid), device=device)[:,None]
        self.degree = (self.neighbors != ids).sum(1, keepdim=True).float()
        _, inv = np.unique(grid//2, axis=0, return_inverse=True)
        self.parent = torch.as_tensor(inv, device=device)
        self.nparents = int(inv.max()) + 1
        self.n = len(grid)
        xy = torch.as_tensor(grid, dtype=torch.float32, device=device)
        self.geometry = torch.cat([(xy-xy.mean(0))/(xy.std(0,unbiased=False)+1),self.degree/4],1)

    def diffuse(self, x):
        return .5*x + .5*x[self.neighbors].mean(1)

    def pool(self, x):
        # One-hot aggregation is avoided; scatter-add is linear in the number of nodes.
        return x.new_zeros((self.nparents,x.shape[1])).index_add(0,self.parent,x)

    def coarse_context(self, x):
        return (self.pool(x)/self.pool(torch.ones_like(x[:,:1])).clamp_min(1))[self.parent]


class PatchEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.SiLU(),nn.AvgPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(128,width))
        self.score = nn.Linear(width,1)

    def forward(self, patches):
        n,q,c,h,w = patches.shape
        z = self.conv(patches.reshape(n*q,c,h,w)).reshape(n,q,-1)
        return (z*self.score(z).softmax(1)).sum(1)


class SpatialEncoder(nn.Module):
    def __init__(self, width, view):
        super().__init__()
        self.view = view
        self.patch = PatchEncoder(width)
        self.geometry = nn.Linear(3,width)
        self.fuse = nn.Sequential(nn.Linear(5*width,width),nn.SiLU(),nn.LayerNorm(width))

    def forward(self, patches, graph):
        g = self.geometry(graph.geometry)
        if self.view == 'geometry':
            return self.fuse(torch.cat([g]+[torch.zeros_like(g)]*4,1))
        h = self.patch(patches)
        if self.view == 'shifted':
            h = h.roll(max(1,len(h)//3),0)
        if self.view == 'local':
            return self.fuse(torch.cat([g,h]+[torch.zeros_like(h)]*3,1))
        p1 = graph.diffuse(h); p2 = graph.diffuse(graph.diffuse(p1)); p4 = graph.diffuse(p2)
        return self.fuse(torch.cat([g,h,h-p1,p1-p4,graph.coarse_context(h)],1))


class ContrastiveAlignment(nn.Module):
    def __init__(self,width,endpoints):
        super().__init__()
        self.image = nn.Linear(width,width)
        self.rna = nn.Sequential(nn.Linear(endpoints,width),nn.SiLU(),nn.Linear(width,width))

    def forward(self,h,alr,valid,temperature=.15,limit=256):
        ids = torch.where(valid)[0]
        if len(ids)<2:
            return h.sum()*0
        ids = ids[torch.randperm(len(ids),device=h.device)[:limit]]
        a = F.normalize(self.image(h[ids]),dim=1)
        b = F.normalize(self.rna(alr[ids]),dim=1)
        logits = a@b.T/temperature
        labels = torch.arange(len(ids),device=h.device)
        return .5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))
