import torch
import torch.nn.functional as F

def ssim_loss(x,y):
 mu_x=x.mean((2,3),True);mu_y=y.mean((2,3),True);vx=((x-mu_x)**2).mean((2,3),True);vy=((y-mu_y)**2).mean((2,3),True);cov=((x-mu_x)*(y-mu_y)).mean((2,3),True);return 1-((2*mu_x*mu_y+.01)*(2*cov+.09)/((mu_x**2+mu_y**2+.01)*(vx+vy+.09))).mean()

def ink(x):
 """Soft foreground map for tensors in [-1, 1], where black ink is high."""
 return ((1-x)/2).clamp(0,1)

def weighted_l1_loss(pred,target,content=None,ink_weight=8.0,content_weight=0.5):
 """L1 with foreground emphasis.

 Plain image L1 is dominated by white background on glyph images.  This loss
 gives target/content stroke pixels more influence, so blank outputs are no
 longer deceptively cheap.
 """
 w=1+ink_weight*ink(target)
 if content is not None and content_weight:
  w=w+content_weight*ink_weight*ink(content)
 return ((pred-target).abs()*w).sum()/w.sum().clamp_min(1)

def ink_dice_loss(pred,target,eps=1e-6):
 p=ink(pred);t=ink(target)
 return 1-(2*(p*t).sum((1,2,3))+eps)/((p+t).sum((1,2,3))+eps)

def sobel_edge_loss(pred,target):
 """Foreground-gradient L1.  It penalizes washed-out/blurred strokes."""
 dev=pred.device;dt=pred.dtype
 kx=torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],device=dev,dtype=dt).view(1,1,3,3)/4
 ky=torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]],device=dev,dtype=dt).view(1,1,3,3)/4
 p=ink(pred);t=ink(target)
 pg=torch.sqrt(F.conv2d(p,kx,padding=1).square()+F.conv2d(p,ky,padding=1).square()+1e-6)
 tg=torch.sqrt(F.conv2d(t,kx,padding=1).square()+F.conv2d(t,ky,padding=1).square()+1e-6)
 return (pg-tg).abs().mean()

def ink_bce_loss(pred,target):
 """Light foreground probability loss, useful for crisper glyph contrast."""
 p=((1-pred)/2).clamp(1e-4,1-1e-4)
 t=ink(target).detach().clamp(0,1)
 return -(t*p.log()+(1-t)*(1-p).log()).mean()

def ink_amount_loss(pred,target):
 """Match per-sample total ink amount.

 Dice/weighted-L1 can miss rare sampling collapses in mostly-white glyph images.
 This term directly penalizes outputs that become nearly blank or too dark.
 """
 p=ink(pred).mean((1,2,3))
 t=ink(target).detach().mean((1,2,3))
 return (p-t).abs().mean()

def background_noise_loss(pred,target,threshold=0.08):
 """Suppress stray black speckles in regions that should be white."""
 p=ink(pred)
 t=ink(target).detach()
 bg=(t<threshold).float()
 return (p*bg).sum()/bg.sum().clamp_min(1)

def _sobel_xy(m):
 dev=m.device;dt=m.dtype
 kx=torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],device=dev,dtype=dt).view(1,1,3,3)/4
 ky=torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]],device=dev,dtype=dt).view(1,1,3,3)/4
 gx=F.conv2d(m,kx,padding=1)
 gy=F.conv2d(m,ky,padding=1)
 return gx,gy

def calligraphy_style_stats(x):
 """Differentiable global style statistics independent of learned encoders.

 Returns ink amount, edge density, horizontal/vertical edge balance and
 multi-scale stroke-width proxies.  These are intentionally character-agnostic,
 so refs with different characters can still supervise writer/calligraphy style.
 """
 m=ink(x)
 gx,gy=_sobel_xy(m)
 edge=torch.sqrt(gx.square()+gy.square()+1e-6)
 ink_amt=m.mean((1,2,3))
 edge_amt=edge.mean((1,2,3))
 hv=(gx.abs().mean((1,2,3))+1e-4)/(gy.abs().mean((1,2,3))+1e-4)
 feats=[ink_amt,edge_amt,torch.log(hv)]
 for k in (3,7,15):
  blur=F.avg_pool2d(m,k,1,k//2)
  feats.append((blur*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1))
 return torch.stack(feats,1)

def reference_style_stats(refs):
 # refs: [B,K,1,H,W]
 b,k=refs.shape[:2]
 return calligraphy_style_stats(refs.flatten(0,1)).view(b,k,-1).mean(1).detach()

def calligraphy_style_stats_loss(pred,refs):
 return F.smooth_l1_loss(calligraphy_style_stats(pred), reference_style_stats(refs))

def calligraphy_style_triplet_loss(pred,refs,content,margin=0.05):
 """Make generated style statistics closer to refs than to printed content."""
 ps=calligraphy_style_stats(pred)
 rs=reference_style_stats(refs)
 cs=calligraphy_style_stats(content).detach()
 d_ref=F.smooth_l1_loss(ps,rs,reduction="none").mean(1)
 d_content=F.smooth_l1_loss(ps,cs,reduction="none").mean(1)
 return F.relu(margin+d_ref-d_content).mean()

def binary_confidence_loss(pred):
 """Push binary-stage outputs away from uncertain gray values."""
 p=ink(pred).clamp(1e-4,1-1e-4)
 return (p*(1-p)).mean()

def content_edge_condition(x):
 """Convert full printed content glyph into a structure/edge hint in [-1,1]."""
 m=ink(x)
 gx,gy=_sobel_xy(m)
 e=torch.sqrt(gx.square()+gy.square()+1e-6)
 e=e/(e.amax((2,3),keepdim=True).clamp_min(1e-4))
 e=F.max_pool2d(e,3,1,1)
 return (1-2*e.clamp(0,1)).clamp(-1,1)
