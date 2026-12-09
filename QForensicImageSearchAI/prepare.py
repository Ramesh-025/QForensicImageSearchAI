"""Convert official SOP metadata or validated generic annotations into manifests."""
import argparse,csv,random
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('dataset',choices=['sop','ffs','gldv2']); p.add_argument('--root',required=True); p.add_argument('--annotations'); p.add_argument('--out',required=True); a=p.parse_args(); root=Path(a.root).resolve(); rows=[]
if a.dataset=='sop':
 for split,file in [('train','Ebay_train.txt'),('test','Ebay_test.txt')]:
  for line in (root/file).read_text().splitlines()[1:]:
   i,c,_,path=line.split(maxsplit=3); rows.append(dict(id=i,label=c,path=str(root/path),split=split,role='both'))
 labels=sorted({r['label'] for r in rows if r['split']=='train'}); val=set(random.Random(42).sample(labels,round(.1*len(labels))))
 for r in rows:
  if r['split']=='train' and r['label'] in val:r['split']='val'
else:
 if not a.annotations:p.error('Provide validated CSV annotations with id,path,label,split,role; FFS also scene,evidence')
 with open(a.annotations) as f: rows=list(csv.DictReader(f))
 for r in rows:r['path']=str(root/r['path'])
 if a.dataset=='ffs' and any(not r.get('scene') or not r.get('evidence') for r in rows):raise ValueError('FFS requires scene and evidence inventory identifiers')
seen={}; ids=set()
for r in rows:
 if r['id'] in ids:raise ValueError('duplicate ID')
 ids.add(r['id']); key=r.get('scene') or r['label']; split=r['split']
 if key in seen and seen[key]!=split:raise ValueError('partition leakage: '+key)
 seen[key]=split
 if not Path(r['path']).is_file():raise FileNotFoundError(r['path'])
with open(a.out,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('Prepared',len(rows),'images')
