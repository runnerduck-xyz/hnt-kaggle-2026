from common import *
import torch
from torch import nn
import torch.nn.functional as F
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
dev='cuda'
class Residual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.f=nn.Sequential(nn.Conv1d(256,256,3,padding=d,dilation=d,bias=False),
            nn.BatchNorm1d(256),nn.ReLU(),nn.Conv1d(256,256,3,padding=1,bias=False),nn.BatchNorm1d(256))
    def forward(self,x):
        return F.relu(x+self.f(x))

class XVector(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(80,256,7,stride=2,padding=3,bias=False),
            nn.BatchNorm1d(256),nn.ReLU(),Residual(1),Residual(2),Residual(3))
        self.expand=nn.Sequential(nn.Conv1d(256,1024,1),nn.BatchNorm1d(1024),nn.ReLU())
        self.att=nn.Sequential(nn.Conv1d(256,64,1),nn.Tanh(),nn.Conv1d(64,1,1))
        self.embed=nn.Sequential(nn.BatchNorm1d(2048),nn.Linear(2048,1536),nn.BatchNorm1d(1536),
            nn.ReLU(),nn.Dropout(.35),nn.Linear(1536,384),nn.BatchNorm1d(384))
        self.l=nn.Linear(384,5)

    def forward(self,x):
        h=self.body(x)
        w=self.att(h).float().softmax(-1)
        z=self.expand(h).float()
        m=(z*w).sum(-1)
        s=((z.square()*w).sum(-1)-m.square()).clamp_min(1e-5).sqrt()
        v=self.embed(torch.cat([m,s],1))
        return self.l(v).float(),v.float()


class SplitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        d=1
        for k in [32,64,128,192]:
            layers.extend([nn.Conv2d(d,k,3,padding=1,stride=2,bias=False),nn.BatchNorm2d(k),nn.SiLU(),
                           nn.Conv2d(k,k,3,padding=1,bias=False),nn.BatchNorm2d(k),nn.SiLU()])
            d=k
        self.body=nn.Sequential(*layers)
        self.embed=nn.Sequential(nn.Linear(d,384),nn.BatchNorm1d(384),nn.ReLU(),nn.Dropout(.3))
        self.l=nn.Linear(384,5)
    def forward(self,x):
        z=self.body(x[:,None])
        v=self.embed(z.amax(dim=3).mean(dim=2))
        return self.l(v).float(),v.float()
