"""Style-modulated U-Net GAN baseline for glyph transfer."""
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

class Down(nn.Module):
 def __init__(self,a,b,norm=True):
  super().__init__();self.m=nn.Sequential(nn.Conv2d(a,b,4,2,1,bias=not norm),nn.InstanceNorm2d(b,affine=True) if norm else nn.Identity(),nn.LeakyReLU(.2,True))
 def forward(self,x):return self.m(x)
class StyledRes(nn.Module):
 def __init__(self,c,style_dim):
  super().__init__();self.c1=nn.Conv2d(c,c,3,1,1);self.n1=nn.InstanceNorm2d(c,affine=False);self.film=nn.Linear(style_dim,2*c);self.c2=nn.Conv2d(c,c,3,1,1);self.n2=nn.InstanceNorm2d(c,affine=True)
 def forward(self,x,s):
  scale,shift=self.film(s).chunk(2,1);h=self.n1(self.c1(x))*(1+scale[:,:,None,None])+shift[:,:,None,None];return x+self.n2(self.c2(torch.relu(h)))
class StyledConv(nn.Module):
 def __init__(self,a,b,style_dim):
  super().__init__();self.c=nn.Conv2d(a,b,3,1,1);self.n=nn.InstanceNorm2d(b,affine=False);self.film=nn.Linear(style_dim,2*b);self.act=nn.ReLU(True)
 def forward(self,x,s):
  scale,shift=self.film(s).chunk(2,1);h=self.n(self.c(x))*(1+scale[:,:,None,None])+shift[:,:,None,None];return self.act(h)
class Generator(nn.Module):
 """128px U-Net; skip connections preserve Chinese glyph topology."""
 def __init__(self,style_dim=256,in_channels=1):
  super().__init__();self.in_channels=in_channels;self.d1=Down(in_channels,64,False);self.d2=Down(64,128);self.d3=Down(128,256);self.d4=Down(256,512);self.mid=StyledRes(512,style_dim)
  self.u3=nn.ConvTranspose2d(512,256,4,2,1);self.r3=StyledConv(512,256,style_dim)
  self.u2=nn.ConvTranspose2d(256,128,4,2,1);self.r2=StyledConv(256,128,style_dim)
  self.u1=nn.ConvTranspose2d(128,64,4,2,1);self.r1=StyledConv(128,64,style_dim);self.out=nn.Sequential(nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(True),nn.Conv2d(32,1,3,1,1),nn.Tanh())
 def forward(self,x,s,ref_map=None):
  if self.in_channels>1:
   if ref_map is None:
    ref_map=torch.ones_like(x)
   x=torch.cat([x,ref_map],1)
  a=self.d1(x);b=self.d2(a);c=self.d3(b);d=self.mid(self.d4(c),s);h=self.r3(torch.cat([self.u3(d),c],1),s);h=self.r2(torch.cat([self.u2(h),b],1),s);h=self.r1(torch.cat([self.u1(h),a],1),s);return self.out(h)
class PatchDiscriminator(nn.Module):
 def __init__(self,cond_channels=1):
  super().__init__();
  def b(a,b,stride=2,norm=True):return nn.Sequential(spectral_norm(nn.Conv2d(a,b,4,stride,1)),nn.InstanceNorm2d(b) if norm else nn.Identity(),nn.LeakyReLU(.2,True))
  self.m=nn.Sequential(b(cond_channels+1,64,norm=False),b(64,128),b(128,256),b(256,512,1),spectral_norm(nn.Conv2d(512,1,4,1,1)))
 def forward(self,x,y):return self.m(torch.cat([x,y],1))
