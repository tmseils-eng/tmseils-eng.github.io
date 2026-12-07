"""Find My Fit: reproducible controlled garment retrieval (illustrations, not photos)."""
import argparse,csv,json,time,platform
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import cv2
from PIL import Image,ImageDraw
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
S=128
COLORS=[(39,59,81),(126,53,45),(40,103,92),(196,152,75),(113,87,143),(210,195,162),(68,78,52),(150,82,114),(81,128,169),(190,94,61),(78,81,82),(166,175,151)]
KINDS=['tee','sweater','jacket','polo','hoodie','vest']; PATTERNS=['plain','horizontal','vertical','checks','dots','diagonal'];VIEWS=['full','crop','mask']
@dataclass
class Record:
    key:str;identity:str;name:str;image:np.ndarray;mask:np.ndarray;bbox:tuple;group:str

def item(i,seed,prefix):
    rng=np.random.default_rng(seed+i);c=tuple(int(x) for x in np.clip(np.array(COLORS[i%12])+rng.integers(-20,21,3),25,230));a=tuple(int(x) for x in np.clip(np.array(c)*.62+rng.integers(35,95,3),20,245))
    return (f'{prefix}{i:03}',KINDS[(i//2)%6],PATTERNS[(i//3)%6],c,a,int(rng.integers(5)),int(rng.integers(-5,6)),int(rng.integers(-5,7)))

def garment(t):
    _,kind,pat,c,a,mark,w,h=t;im=Image.new('RGB',(160,160),c);m=Image.new('L',(160,160));d=ImageDraw.Draw(m);l=48-w;r=112+w;b=137+h
    if kind=='vest':pts=[(l,25),(68,19),(80,32),(92,19),(r,25),(r-6,60),(r,b),(l,b),(l+6,60)]
    else:
        short=kind in ['tee','polo'];e=69 if short else 116;left=17 if short else 25;right=160-left
        pts=[(l,28),(65,19),(80,26),(95,19),(r,28),(right,46 if short else e),(r+9,67 if short else e+4),(r-3,55),(r,b),(l,b),(l+3,55),(l-9,67 if short else e+4),(left,46 if short else e)]
    d.polygon(pts,fill=255);d=ImageDraw.Draw(im)
    if pat in ['horizontal','checks']:
        for y in range(12,160,17):d.rectangle((0,y,159,y+5),fill=a)
    if pat in ['vertical','checks']:
        for x in range(5,160,20):d.rectangle((x,0,x+4,159),fill=a)
    if pat=='dots':
        for y in range(10,160,17):
            for x in range(10,160,17):d.ellipse((x,y,x+5,y+5),fill=a)
    if pat=='diagonal':
        for z in range(-160,220,22):d.line((z,0,z+160,160),fill=a,width=6)
    dark=tuple(max(0,x-28) for x in c);light=tuple(min(255,x+30) for x in c)
    d.line((l+4,55,l+3,b-5,r-3,b-5,r-4,55),fill=dark,width=2)
    if kind=='hoodie':d.arc((52,8,108,65),0,180,fill=dark,width=5);d.line((70,43,67,83),fill=light,width=2);d.line((90,43,93,83),fill=light,width=2);d.rounded_rectangle((57,100,103,122),radius=6,outline=dark,width=2)
    elif kind=='polo':d.polygon([(63,20),(80,33),(69,46),(57,29)],fill=dark);d.polygon([(97,20),(80,33),(91,46),(103,29)],fill=dark);d.line((80,33,80,66),fill=dark,width=3)
    else:d.arc((61,9,99,38),0,180,fill=dark,width=5)
    if kind=='jacket':d.line((80,25,80,b),fill=dark,width=4)
    if mark==0:d.rectangle((91,60,105,72),outline=light,width=2)
    elif mark==1:d.ellipse((90,59,102,71),fill=light)
    elif mark==2:d.line((57,81,103,81),fill=light,width=3)
    elif mark==3:d.polygon([(95,58),(105,72),(85,72)],fill=light)
    else:d.rounded_rectangle((56,101,70,117),radius=2,outline=light,width=2)
    yy,xx=np.mgrid[:160,:160];shade=1+.075*np.cos(xx/9)+.055*np.sin(yy/12);return np.clip(np.asarray(im)*shade[...,None],0,255).astype(np.uint8),np.asarray(m).copy()

def render(t,seed,group,key):
    rng=np.random.default_rng(seed);yy,xx=np.mgrid[:S,:S];clean=group=='catalog'
    if clean:base=np.array([234,232,225]);bg=np.broadcast_to(base,(S,S,3)).copy().astype(float);scale=.70;angle=0;dx=dy=0;brightness=1.
    else:
        strength={'low':.25,'medium':.65,'high':1.0}[group];base=np.asarray(COLORS[int(rng.integers(12))],float)*strength+np.array([232,230,224])*(1-strength);bg=np.broadcast_to(base,(S,S,3)).copy()
        for _ in range({'low':2,'medium':6,'high':12}[group]):
            x,y=rng.integers(-35,120,2);bw,bh=rng.integers(15,75,2);color=np.array(COLORS[int(rng.integers(12))])*strength+base*(1-strength);bg[max(0,y):max(0,min(S,y+bh)),max(0,x):max(0,min(S,x+bw))]=color
        bg+=np.sin(xx/7+yy/11)[...,None]*13*strength;scale=rng.uniform(.48,.82);angle=rng.uniform(-23,23);dx,dy=rng.integers(-14,15,2);brightness=rng.uniform(.72,1.26)
    rgb,m=garment(t);M=cv2.getRotationMatrix2D((80,80),angle,scale);M[:,2]+=np.array([64-80+dx,64-80+dy]);fg=cv2.warpAffine(rgb,M,(S,S));mask=cv2.warpAffine(m,M,(S,S));alpha=mask.astype(float)/255;bg+=rng.normal(0,2.0 if clean else 5.0,(S,S,1));out=np.clip(bg*(1-alpha[...,None])+np.clip(fg.astype(float)*brightness,0,255)*alpha[...,None],0,255).astype('uint8')
    if group=='high' and rng.random()<.6:
        x=int(rng.integers(35,85));y=int(rng.integers(35,90));bw=int(rng.integers(10,24));bh=int(rng.integers(8,22));out[y:y+bh,x:x+bw]=np.clip(bg[y:y+bh,x:x+bw],0,255);mask[y:y+bh,x:x+bw]=0
    ys,xs=np.where(mask>100);return Record(key,t[0],f'{t[2].capitalize()} {t[1]} · {t[0]}',out,mask,(int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)),group)

def letterbox(im,size=S):
    scale=size/max(im.shape[:2]);sz=(max(1,round(im.shape[1]*scale)),max(1,round(im.shape[0]*scale)));im=cv2.resize(im,sz,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR);canvas=np.full((size,size,3),224,np.uint8);y=(size-im.shape[0])//2;x=(size-im.shape[1])//2;canvas[y:y+im.shape[0],x:x+im.shape[1]]=im;return canvas

def get_view(rec,view,size=S):
    if view=='full':return letterbox(rec.image,size)
    x0,y0,x1,y1=rec.bbox;h,w=rec.image.shape[:2];p=max(2,int(.05*max(x1-x0,y1-y0)));x0=max(0,x0-p);y0=max(0,y0-p);x1=min(w,x1+p);y1=min(h,y1+p);im=rec.image[y0:y1,x0:x1].copy()
    if view=='mask':im[rec.mask[y0:y1,x0:x1]<=100]=[224,224,224]
    return letterbox(im,size)

def unit(x):
    x=np.asarray(x,dtype=np.float32);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def hsv(im):
    h=cv2.cvtColor(cv2.resize(im,(S,S)),cv2.COLOR_RGB2HSV);return unit(cv2.calcHist([h],[0,1,2],None,[12,4,4],[0,180,0,256,0,256]).ravel())
HOG=cv2.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9)
def hog(im):return unit(HOG.compute(cv2.cvtColor(cv2.resize(im,(64,64)),cv2.COLOR_RGB2GRAY)).ravel())
class CNN(nn.Module):
    def __init__(self,n):
        super().__init__();layers=[];prev=3
        for ch in [24,48,64]:layers.extend([nn.Conv2d(prev,ch,3,padding=1),nn.BatchNorm2d(ch),nn.ReLU(),nn.MaxPool2d(2)]);prev=ch
        self.encoder=nn.Sequential(*layers,nn.Conv2d(64,96,3,padding=1),nn.BatchNorm2d(96),nn.ReLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(864,128));self.classifier=nn.Linear(128,n)
    def forward(self,x):return self.classifier(self.encoder(x))
def tensor(images):return torch.from_numpy(np.stack([cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA) for im in images])).permute(0,3,1,2).float()/255

def train(items,epochs,seed,device):
    images=[];labels=[]
    for i,t in enumerate(items):
        for j in range(12):
            r=render(t,seed+10000+i*30+j,['low','medium','high'][j%3],'');images.append(get_view(r,VIEWS[(j//3)%3]));labels.append(i)
        images.append(render(t,seed+90000+i,'catalog','').image);labels.append(i)
    loader=DataLoader(TensorDataset(tensor(images),torch.tensor(labels)),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed));model=CNN(len(items)).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001);lossfn=nn.CrossEntropyLoss();history=[]
    for epoch in range(epochs):
        model.train();loss_total=correct=count=0
        for x,y in loader:
            x,y=x.to(device),y.to(device);opt.zero_grad();pred=model(x);loss=lossfn(pred,y);loss.backward();opt.step();loss_total+=loss.item()*len(y);correct+=int((pred.argmax(1)==y).sum());count+=len(y)
        history.append({'epoch':epoch+1,'loss':loss_total/count,'train_accuracy':correct/count});print('epoch',epoch+1,history[-1],flush=True)
    return model.eval(),history

def cnn_features(model,images,device):
    with torch.inference_mode():return unit(torch.cat([model.encoder(x.to(device)).cpu() for x in tensor(images).split(64)]).numpy())
def metrics(ranks):
    r=np.asarray(ranks);return {'top1':float(np.mean(r<=1)),'top5':float(np.mean(r<=5)),'mrr':float(np.mean(1/r)),'median_rank':float(np.median(r)),'n':len(r)}
def interval(ranks,ids,seed=51):
    ids=np.asarray(ids);groups=[np.where(ids==i)[0] for i in np.unique(ids)];rng=np.random.default_rng(seed);r=np.asarray(ranks);stat=[]
    for _ in range(1000):
        ix=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);stat.append(np.mean(r[ix]==1))
    return [float(x) for x in np.percentile(stat,[2.5,97.5])]
def evaluate(features,queries,gallery):
    truth=np.array([r.identity for r in gallery]);qids=[r.identity for r in queries];groups=np.array([r.group for r in queries]);results=[];rankings={}
    for view,method,q,g in features:
        scores=q@g.T;order=np.argsort(-scores,axis=1,kind='stable');hits=truth[order]==np.array(qids)[:,None];assert hits.any(1).all();ranks=hits.argmax(1)+1;key=f'{method}/{view}'
        results.append({'method':method,'view':view,**metrics(ranks),'ci95_top1':interval(ranks,qids),'by_group':{s:metrics(ranks[groups==s]) for s in sorted(set(groups))}})
        rankings[key]=[{'query':a.key,'identity':a.identity,'group':a.group,'rank':int(rank),'matches':[{'key':gallery[j].key,'identity':gallery[j].identity,'score':round(float(scores[i,j]),5),'correct':bool(truth[j]==a.identity)} for j in order[i,:5]]} for i,(a,rank) in enumerate(zip(queries,ranks))]
    return results,rankings

def save_outputs(out,queries,gallery,results,rankings,meta,history=None,save_images=True):
    out.mkdir(parents=True,exist_ok=True);payload={'meta':meta,'results':results,'rankings':rankings,'training':history or [],'queries':[{'key':r.key,'identity':r.identity,'name':r.name,'group':r.group} for r in queries],'gallery':[{'key':r.key,'identity':r.identity,'name':r.name} for r in gallery]};(out/'results.json').write_text(json.dumps(payload,indent=2));(out/'results.js').write_text('window.FMF_DATA = '+json.dumps(payload,separators=(',',':'))+';\n')
    with (out/'metrics.csv').open('w',newline='') as f:
        fields=['method','view','n','top1','top5','mrr','median_rank','ci95_low','ci95_high'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r[k] for k in fields[:-2]}|{'ci95_low':r['ci95_top1'][0],'ci95_high':r['ci95_top1'][1]} for r in results])
    with (out/'per_query.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['condition','query','identity','group','rank']);w.writerows([k,x['query'],x['identity'],x['group'],x['rank']] for k,v in rankings.items() for x in v)
    if save_images:
        (out/'images').mkdir(exist_ok=True)
        for r in queries+gallery:
            for v in VIEWS:Image.fromarray(get_view(r,v)).save(out/'images'/f'{r.key}_{v}.jpg',quality=85,optimize=True)
    return payload

def fuse(parts,weights):return np.concatenate([np.sqrt(w)*x for w,x in zip(weights,parts)],axis=1)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('../assets'));ap.add_argument('--epochs',type=int,default=12);ap.add_argument('--seed',type=int,default=566);ap.add_argument('--train-identities',type=int,default=96);ap.add_argument('--test-identities',type=int,default=60);a=ap.parse_args();start=time.perf_counter();torch.manual_seed(a.seed);torch.set_num_threads(min(4,torch.get_num_threads()));cv2.setNumThreads(1);device='cuda' if torch.cuda.is_available() else 'cpu';torch.use_deterministic_algorithms(True,warn_only=True)
    tr=[item(i,a.seed+100000,'train') for i in range(a.train_identities)];te=[item(i,a.seed+200000,'test') for i in range(a.test_identities)];model,history=train(tr,a.epochs,a.seed,device);a.out.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':model.cpu().state_dict(),'n_classes':len(tr),'seed':a.seed},a.out/'cnn.pt');model.to(device);queries=[];gallery=[]
    for i,t in enumerate(te):
        gallery.append(render(t,a.seed+300000+i,'catalog',f'g{i:03}'))
        for j,group in enumerate(['low','medium','high']):queries.append(render(t,a.seed+400000+i*3+j,group,f'q{i:03}_{group}'))
    features=[]
    for v in VIEWS:
        q=[get_view(r,v) for r in queries];g=[get_view(r,v) for r in gallery];qh,gh=np.stack([hsv(x) for x in q]),np.stack([hsv(x) for x in g]);qo,go=np.stack([hog(x) for x in q]),np.stack([hog(x) for x in g]);qc,gc=cnn_features(model,q,device),cnn_features(model,g,device)
        features.extend([(v,'HSV',qh,gh),(v,'HOG',qo,go),(v,'CNN',qc,gc),(v,'Fusion',fuse([qh,qo,qc],[.35,.25,.40]),fuse([gh,go,gc],[.35,.25,.40]))])
    results,rankings=evaluate(features,queries,gallery);meta={'dataset':'Controlled synthetic illustrations (new experiment; not DeepFashion2)','seed':a.seed,'epochs':a.epochs,'train_identities':len(tr),'training_images':len(tr)*13,'test_identities':len(te),'gallery':len(gallery),'queries':len(queries),'device':device,'torch':torch.__version__,'opencv':cv2.__version__,'numpy':np.__version__,'python':platform.python_version(),'seconds':round(time.perf_counter()-start,2),'fusion_weights':{'HSV':.35,'HOG':.25,'CNN':.40},'note':'Oracle crop/mask; no detector. Exactly one positive catalog item per query. Cluster bootstrap intervals reflect identities in this simulation.'};save_outputs(a.out,queries,gallery,results,rankings,meta,history);print('DONE',[(r['method'],r['view'],round(r['top1'],3)) for r in results])
if __name__=='__main__':main()
