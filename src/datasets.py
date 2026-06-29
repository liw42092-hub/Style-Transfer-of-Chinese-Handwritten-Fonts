import json, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

def to_minus_one(x):
 """Module-level transform: picklable by Windows DataLoader worker processes."""
 return x * 2 - 1

def normalize_glyph(im, size=128, pad=12):
 """Crop ink bbox, keep aspect ratio, and center-pad to a square canvas.

 Raw calligraphy images in the public dataset have different aspect ratios and
 tight/loose margins.  Training directly on a resized rectangle gives the model
 contradictory geometry, so every source image is normalized at load time.
 """
 im=ImageOps.grayscale(im)
 a=np.asarray(im,np.uint8)
 mask=a < min(245, int(np.percentile(a, 92)))
 ys,xs=np.where(mask)
 if len(xs):
  extra=max(2,int(max(xs.max()-xs.min()+1,ys.max()-ys.min()+1)*.06))
  a=a[max(0,ys.min()-extra):min(a.shape[0],ys.max()+extra+1),max(0,xs.min()-extra):min(a.shape[1],xs.max()+extra+1)]
  im=Image.fromarray(a)
 w,h=im.size
 scale=(size-2*pad)/max(w,h)
 nw,nh=max(1,int(w*scale)),max(1,int(h*scale))
 im=im.resize((nw,nh),Image.Resampling.LANCZOS)
 out=Image.new('L',(size,size),255)
 out.paste(im,((size-nw)//2,(size-nh)//2))
 return out

def keep_style(style_id, style_filter=None):
 if not style_filter or style_filter=='any':return True
 is_unlabeled=style_id.startswith('calligraphy_unlabeled')
 is_casia_correct=style_id.startswith('casia_correct_')
 is_casia=style_id.startswith('casia_')
 if style_filter in ('calligraphy','calligraphy_all','shufa'):
  return not is_casia and not is_casia_correct
 if style_filter in ('calligraphy_labeled','shufa_labeled'):
  return not is_unlabeled and not is_casia and not is_casia_correct
 if style_filter in ('calligraphy_unlabeled','shufa_unlabeled'):
  return is_unlabeled
 if style_filter in ('handwriting','casia_correct'):
  return is_casia_correct
 if style_filter=='casia':
  return is_casia and not is_casia_correct
 return True

class WriterDataset(Dataset):
 def __init__(self,manifest,root,num_refs=8,augment=False,style_filter=None,include_styles=None,exclude_styles=None):
  self.root=Path(root);self.rows=[json.loads(x) for x in Path(manifest).read_text(encoding='utf8').splitlines() if x];self.rows=[x for x in self.rows if '__MACOSX' not in x['target_path'] and '/._' not in x['target_path'].replace('\\','/')];self.rows=[x for x in self.rows if keep_style(x['style_id'],style_filter)];self.k=num_refs;self.style_filter=style_filter
  self.allow_self_refs=False
  self.target_ref_prob=0.0
  self.target_ref_count=1
  self.ref_sampling='random'
  self.similar_ref_topk=64
  self.similar_ref_candidates=256
  self._content_vec_cache={}
  include_styles=set(include_styles or [])
  exclude_styles=set(exclude_styles or [])
  if include_styles:self.rows=[x for x in self.rows if x['style_id'] in include_styles]
  if exclude_styles:self.rows=[x for x in self.rows if x['style_id'] not in exclude_styles]
  if not self.rows:raise ValueError(f'No samples left after style_filter={style_filter} for manifest={manifest}')
  self.by_style={}
  for x in self.rows:self.by_style.setdefault(x['style_id'],[]).append(x)
  self.by_char={}
  for x in self.rows:self.by_char.setdefault(x['char'],[]).append(x)
  self.tf=T.Compose(([T.RandomAffine(3,translate=(.025,.025),scale=(.94,1.06),fill=255)] if augment else [])+[T.ToTensor(),T.Lambda(to_minus_one)])
 def img(self,p):return self.tf(normalize_glyph(Image.open(self.root/p),128,12))
 def content_vec(self,row):
  p=row['content_path']
  if p not in self._content_vec_cache:
   im=normalize_glyph(Image.open(self.root/p),32,3)
   a=np.asarray(im,np.float32)/255.0
   ink=(1.0-a).reshape(-1)
   n=np.linalg.norm(ink)+1e-6
   self._content_vec_cache[p]=ink/n
  return self._content_vec_cache[p]
 def ref_pool(self,x):
  pool=self.by_style[x['style_id']] if self.allow_self_refs else ([z for z in self.by_style[x['style_id']] if z['target_path']!=x['target_path']] or self.by_style[x['style_id']])
  if self.ref_sampling in ('similar_content','similar','component') and len(pool)>self.k:
   cand=pool
   if len(cand)>int(self.similar_ref_candidates):
    cand=random.sample(cand,int(self.similar_ref_candidates))
   q=self.content_vec(x)
   scored=[]
   for z in cand:
    v=self.content_vec(z)
    scored.append((float(((q-v)**2).mean()),z))
   scored.sort(key=lambda t:t[0])
   top=max(self.k,min(len(scored),int(self.similar_ref_topk)))
   pool=[z for _,z in scored[:top]]
  return pool
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  x=self.rows[i]; pool=self.ref_pool(x)
  refs=[]
  if self.target_ref_prob>0 and random.random()<self.target_ref_prob:
   refs=[x]*min(self.k,max(1,int(self.target_ref_count)))
  refs+=random.choices(pool,k=max(0,self.k-len(refs)))
  neg_pool=[z for z in self.by_char.get(x['char'],[]) if z['style_id']!=x['style_id']]
  if not neg_pool:
   neg_pool=[z for z in self.rows if z['style_id']!=x['style_id']] or self.rows
  neg=random.choice(neg_pool)
  try:
   structure_id=int(x.get('structure_id',0))
  except Exception:
   structure_id=0
  return {'content':self.img(x['content_path']),'target':self.img(x['target_path']),'refs':torch.stack([self.img(z['target_path']) for z in refs]),'neg':self.img(neg['target_path']),'style_id':x['style_id'],'char':x['char'],'structure_id':structure_id}
