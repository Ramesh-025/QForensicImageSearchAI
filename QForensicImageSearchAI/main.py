import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from model import Model,Quantum
from data import Images,read_manifest,relevant,synthetic,tensor

def save(path,obj): Path(path).write_text(json.dumps(obj,indent=2))
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
def embed(model,rows,args,corruption=None):
    model.eval(); out=[]
    with torch.no_grad():
        for x,_ in DataLoader(Images(rows,args.size,corruption),batch_size=args.batch): out.append(model(x.to(args.device),args.shots,args.readout)[0].cpu())
    return torch.cat(out).numpy()
def ranking(q,g):
    try:
        import faiss
        ix=faiss.IndexFlatIP(g.shape[1]); ix.add(g.astype('float32')); return ix.search(q.astype('float32'),len(g))[1]
    except ImportError: return np.argsort(-(q@g.T),axis=1,kind='stable')
def metrics(q,g,qr,gr):
    results=[]
    for i in range(len(qr)):
        order=ranking(q[i:i+1],g)[0]; order=[j for j in order if qr[i]['id']!=gr[j]['id']]; y=np.array([relevant(qr[i],gr[j]) for j in order],dtype=float); total=y.sum()
        if not total: continue
        p=np.cumsum(y)/np.arange(1,len(y)+1); r={'id':qr[i]['id'],'AP':float((p*y).sum()/total)}
        for k in (1,5,10,20):
            z=y[:k]; discount=1/np.log2(np.arange(2,len(z)+2)); ideal=discount[:min(int(total),len(z))].sum(); r.update({f'P@{k}':float(z.sum()/k),f'R@{k}':float(z.sum()/total),f'NDCG@{k}':float((z*discount).sum()/ideal) if ideal else 0.})
        results.append(r)
    if not results: raise ValueError('No queries with relevant gallery items')
    return {'mean':{k:float(np.mean([r[k] for r in results])) for k in results[0] if k!='id'},'queries':results,'excluded_no_positive':len(qr)-len(results)}
def split(rows,name):
    r=[x for x in rows if x['split']==name]; q=[x for x in r if x.get('role')=='query']; g=[x for x in r if x.get('role')=='gallery']; return (q,g) if q and g else (r,r)
def evaluate(m,rows,a,name='test',corruption=None):
    q,g=split(rows,name); return metrics(embed(m,q,a,corruption),embed(m,g,a),q,g)
def train(m,rows,a):
    tr=[r for r in rows if r['split']=='train']; ds=Images(tr,a.size); opt=torch.optim.Adam([{'params':m.cnn.parameters(),'lr':1e-5},{'params':m.quantum.parameters(),'lr':1e-3},{'params':[p for n,p in m.named_parameters() if not n.startswith(('cnn.','quantum.','vit.'))],'lr':1e-4}]+([{'params':m.vit.parameters(),'lr':1e-5}] if m.vit is not None else []),weight_decay=1e-4)
    best=-1; stale=0; history=[]; rng=random.Random(a.seed); groups={}
    for i,r in enumerate(tr): groups.setdefault(r['label'],[]).append(i)
    for ep in range(a.epochs):
        m.train(); losses=[]
        if m.vit is not None:
            for block in list(m.cnn.children())[:6]+list(m.vit.blocks)[:6]:
                for p in block.parameters(): p.requires_grad_(ep>=10)
        for _ in range(max(1,len(tr)//a.batch)):
            labels=rng.sample(list(groups),min(len(groups),max(2,a.batch//4))); ids=[i for label in labels for i in rng.choices(groups[label],k=4)]
            x=torch.stack([ds[i][0] for i in ids]).to(a.device); e,q,_=m(x); pos=torch.tensor([[relevant(tr[i],tr[j]) for j in ids] for i in ids],device=a.device); neg=~pos; neg &= torch.tensor([[tr[i]['id']!=tr[j]['id'] for j in ids] for i in ids],device=a.device); valid=pos.any(1)&neg.any(1)
            if not valid.any(): continue
            def trip(z,margin):
                d=torch.cdist(F.normalize(z),F.normalize(z)); return F.relu(d.masked_fill(~pos,-1).max(1).values-d.masked_fill(~neg,10).min(1).values+margin)[valid].mean()
            sim=e@e.T; rank=F.relu(.1-sim.masked_fill(~pos,10).min(1).values+sim.masked_fill(~neg,-10).max(1).values)[valid].mean(); loss=trip(e,.2)+rank
            if a.variant!='classical': loss=loss+trip(q,.2)+1e-4*sum(p.square().mean() for p in m.quantum.parameters())
            if a.variant!='no_robustness':
                from data import degrade
                kind=rng.choice(['blur','jpeg','noise','illumination','occlusion','tampering']); xx=torch.stack([tensor(degrade(Image.open(tr[i]['path']).convert('RGB'),kind,0,seed=ep+i),a.size) for i in ids]).to(a.device); loss=loss+.3*(e-m(xx)[0]).square().sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        if not losses: raise ValueError('No valid positive/negative training batches')
        val=evaluate(m,rows,a,'val')['mean']['AP']; history.append({'epoch':ep+1,'loss':float(np.mean(losses)),'val_mAP':val}); print(history[-1],flush=True)
        if val>best+0.0005: best=val; stale=0; torch.save(m.state_dict(),Path(a.out)/'model.pt')
        else: stale+=1
        if stale>=10: break
    save(Path(a.out)/'history.json',history); m.load_state_dict(torch.load(Path(a.out)/'model.pt',map_location=a.device,weights_only=True))
def explain(m,a,rows):
    q,g=split(rows,'test'); query=tensor(Image.open(a.query).convert('RGB'),a.size)[None].to(a.device); ge=embed(m,g,a); m.eval(); e,_,w=m(query); fmap=m.feature_map; scores=(e.detach().cpu().numpy()@ge.T)[0]; order=np.argsort(-scores)[:a.top_k]; report=[]
    for j in order:
        target=(e*torch.tensor(ge[j],device=a.device)).sum(); grad=torch.autograd.grad(target,fmap,retain_graph=True)[0]; cam=(grad.mean((2,3),keepdim=True)*fmap).sum(1).relu(); cam=F.interpolate(cam[:,None],size=(a.size,a.size),mode='bilinear',align_corners=False)[0,0]; cam=cam/(cam.max()+1e-8); Image.fromarray((cam.detach().cpu().numpy()*255).astype('uint8')).save(Path(a.out)/f'cam_{j}.png'); report.append({'id':g[j]['id'],'path':g[j]['path'],'cosine':float(scores[j]),'heatmap':f'cam_{j}.png','status':'manual review; not forensic identification'})
    save(Path(a.out)/'retrieval.json',report)
def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['smoke-test','train','evaluate','robustness','index','retrieve','explain']); p.add_argument('--manifest'); p.add_argument('--out',default='outputs'); p.add_argument('--checkpoint'); p.add_argument('--query'); p.add_argument('--top-k',type=int,default=5); p.add_argument('--qubits',type=int,default=16); p.add_argument('--layers',type=int,default=4); p.add_argument('--batch',type=int,default=8); p.add_argument('--epochs',type=int,default=100); p.add_argument('--size',type=int,default=224); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--tiny',action='store_true'); p.add_argument('--no-pretrained',action='store_true'); p.add_argument('--variant',default='full',choices=['full','classical','mlp','no_attention','fixed_fusion','no_robustness']); p.add_argument('--shots',type=int,default=0); p.add_argument('--readout',type=float,default=0.); a=p.parse_args(); Path(a.out).mkdir(parents=True,exist_ok=True); seed(a.seed)
    if a.command=='smoke-test': a.manifest=synthetic(Path(a.out)/'synthetic'); a.tiny=True; a.qubits=4; a.layers=2; a.size=32; a.epochs=1; a.batch=8; torch.set_num_threads(2)
    if not a.manifest: p.error('--manifest required')
    rows=read_manifest(a.manifest); m=Model(a.qubits,a.layers,a.tiny,not a.no_pretrained and not a.checkpoint,a.variant).to(a.device)
    if a.checkpoint: m.load_state_dict(torch.load(a.checkpoint,map_location=a.device,weights_only=True))
    if a.command in ('train','smoke-test'):
        train(m,rows,a); save(Path(a.out)/'metrics.json',evaluate(m,rows,a)); save(Path(a.out)/'config.json',vars(a)|{'manifest':str(a.manifest)})
    elif not a.checkpoint: p.error('--checkpoint required for evaluation or retrieval')
    elif a.command=='evaluate': save(Path(a.out)/'metrics.json',evaluate(m,rows,a))
    elif a.command=='robustness':
        clean=evaluate(m,rows,a)['mean']['AP']; result=[]
        for kind in ['blur','jpeg','noise','illumination','occlusion','tampering']:
            for level in range(3):
                v=evaluate(m,rows,a,corruption=(kind,level))['mean']['AP']; result.append(dict(kind=kind,level=level,mAP=v,retention=v/clean if clean else None))
        save(Path(a.out)/'robustness.json',result)
    elif a.command=='index':
        _,g=split(rows,'test'); np.save(Path(a.out)/'gallery.npy',embed(m,g,a)); save(Path(a.out)/'gallery.json',g)
    else:
        if not a.query: p.error('--query required')
        explain(m,a,rows)
if __name__=='__main__': main()
