import csv,random,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFilter,ImageEnhance
import numpy as np
import torch
from torch.utils.data import Dataset

def read_manifest(path):
    with open(path,newline='') as f: rows=list(csv.DictReader(f))
    for r in rows:
        p=Path(r['path']); r['path']=str(p if p.is_absolute() else Path(path).parent/p)
    return rows

def relevant(a,b):
    if a['id']==b['id']: return False
    if a.get('scene') and a.get('evidence'):
        return a['scene']==b.get('scene') and bool(set(a['evidence'].split('|'))&set(b.get('evidence','').split('|')))
    return a['label']==b['label']

def degrade(im,kind,level=1,seed=42):
    import io
    rng=np.random.default_rng(seed); level=int(level); a=np.array(im)
    if kind=='blur': return im.filter(ImageFilter.GaussianBlur([1,2,3][level]))
    if kind=='jpeg':
        b=io.BytesIO(); im.save(b,format='JPEG',quality=[70,50,30][level]); b.seek(0); return Image.open(b).convert('RGB')
    if kind=='illumination': a=255*(a/255.)**[1.3,1.8,2.5][level]
    elif kind=='noise': a=a+rng.normal(0,[5,15,25][level],a.shape)
    elif kind in ('occlusion','tampering'):
        h,w=a.shape[:2]; s=max(1,int(min(h,w)*np.sqrt([.1,.2,.3][level]))); y=int(rng.integers(0,h-s+1)); x=int(rng.integers(0,w-s+1)); a[y:y+s,x:x+s]=0 if kind=='occlusion' else a[:s,:s].copy()
    return Image.fromarray(np.clip(a,0,255).astype('uint8'))

def tensor(im,size):
    from PIL import ImageOps
    im=ImageOps.pad(im.convert('RGB'),(size,size)); a=torch.from_numpy(np.array(im).copy()).permute(2,0,1).float()/255
    return (a-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
class Images(Dataset):
    def __init__(self,rows,size=224,corruption=None): self.rows=rows; self.size=size; self.corruption=corruption
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        with Image.open(self.rows[i]['path']) as f: im=f.convert('RGB')
        if self.corruption: im=degrade(im,*self.corruption,seed=i)
        return tensor(im,self.size),i

def synthetic(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True); rows=[]
    for k in range(12):
        split=['train','val','test'][k//4]
        for j in range(4):
            im=Image.new('RGB',(64,64),(20,20,20)); d=ImageDraw.Draw(im); color=((k*73)%230+20,(k*43)%230+20,(k*97)%230+20); d.rectangle((8+j,8,42+j,42),fill=color); d.line((0,k*4,63,k*4),fill='white',width=2); p=root/f'{k}_{j}.png'; im.save(p); rows.append(dict(id=p.stem,path=p.name,label=str(k),split=split,role='query' if j==0 else 'gallery'))
    with open(root/'manifest.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    return root/'manifest.csv'
