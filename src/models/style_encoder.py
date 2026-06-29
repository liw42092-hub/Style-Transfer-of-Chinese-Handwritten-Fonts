import torch, torch.nn as nn
class StyleEncoder(nn.Module):
 def __init__(self,dim=256):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(1,64,5,2,2),nn.SiLU(),nn.Conv2d(64,128,4,2,1),nn.SiLU(),nn.Conv2d(128,256,4,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d(1));self.fc=nn.Linear(256,dim)
 def forward(self,x):
  b,k=x.shape[:2];return self.fc(self.net(x.flatten(0,1)).flatten(1)).view(b,k,-1).mean(1)
