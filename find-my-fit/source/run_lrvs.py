"""Paired LRVS-Fashion subset. Query-only crops; no public redistribution of photographs."""
import argparse,csv,json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2,torch
from PIL import Image
from torchvision import models,transforms
from experiment import letterbox,hsv,hog,unit,fuse,evaluate,save_outputs
REGIONS={'Upper Body':(.10,.08,.90,.66),'Outwear':(.08,.06,.92,.83),'Lower Body':(.10,.35,.90,1.),'Whole Body':(.08,.05,.92,.96),'Feet':(.04,.55,.96,1.),'Head':(.12,0,.88,.53),'Neck':(.12,.02,.88,.52),'Waist':(.08,.25,.92,.75),'Hands':(0,.18,1.,.90),'Bags':(0,.15,1.,.91)}
VIEWS=['full','center','category']
def view(im,category,mode):
    if mode=='full':return letterbox(im,224)
    x0,y0,x1,y1=(.12,.12,.88,.88) if mode=='center' else REGIONS.get(category,(.12,.12,.88,.88))
    h,w=im.shape[:2];return letterbox(im[int(y0*h):max(int(y0*h)+1,round(y1*h)),int(x0*w):max(int(x0*w)+1,round(x1*w))],224)
def run(root,out):
    start=time.perf_counter();torch.set_num_threads(4);cv2.setNumThreads(1)
    rows=list(csv.DictReader((root/'manifest.csv').open()));assert len(rows)>=5 and len({r['product_id'] for r in rows})==len(rows)
    queries=[];gallery=[];rawq=[];rawg=[]
    for i,r in enumerate(rows):
        q,g=[np.asarray(Image.open(root/r[k]).convert('RGB')) for k in ('query','gallery')];assert not np.array_equal(q,g)
        ident=f'{i:04d}';queries.append(SimpleNamespace(key='q'+ident,identity=ident,name='Pair '+ident,group=r['category']));gallery.append(SimpleNamespace(key='g'+ident,identity=ident,name='Pair '+ident,group=r['category']));rawq.append(q);rawg.append(g)
    weights=root/'mobilenet_v3_small-047dcff4.pth';digest=hashlib.sha256(weights.read_bytes()).hexdigest();assert digest.startswith('047dcff4'),digest
    model=models.mobilenet_v3_small(weights=None);model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));model.classifier=torch.nn.Identity();model.eval()
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def mobile(images):
        with torch.inference_mode():return unit(torch.cat([model(torch.stack([transform(Image.fromarray(im)) for im in images[i:i+32]])) for i in range(0,len(images),32)]).numpy())
    funcs={'HSV':lambda images:np.stack([hsv(x) for x in images]),'HOG':lambda images:np.stack([hog(x) for x in images]),'MobileNetV3':mobile}
    gs=[view(x,'','full') for x in rawg];gfeat={k:f(gs) for k,f in funcs.items()};features=[]
    for v in VIEWS:
        print('Running',v,flush=True);qs=[view(x,r['category'],v) for x,r in zip(rawq,rows)];qfeat={k:f(qs) for k,f in funcs.items()}
        for k in funcs:features.append((v,k,qfeat[k],gfeat[k]))
        features.append((v,'Fusion',fuse(list(qfeat.values()),[.35,.25,.4]),fuse(list(gfeat.values()),[.35,.25,.4])))
    results,rankings=evaluate(features,queries,gallery)
    rng=np.random.default_rng(566);paired=[]
    for m in ['HSV','HOG','MobileNetV3','Fusion']:
        a=np.array([r['rank']==1 for r in rankings[m+'/full']]);
        for v in VIEWS[1:]:
            b=np.array([r['rank']==1 for r in rankings[m+'/'+v]]);d=b.astype(float)-a;ci=np.percentile(d[rng.integers(0,len(d),(5000,len(d)))].mean(axis=1),[2.5,97.5]);paired.append(dict(method=m,view=v,delta=float(d.mean()),ci95=ci.tolist(),corrected=int((b&~a).sum()),regressed=int((a&~b).sum())))
    meta=dict(dataset='LRVS-Fashion paired product subset',gallery=len(gallery),queries=len(queries),seed=566,device='CPU',weights_sha256=digest,torch=torch.__version__,seconds=round(time.perf_counter()-start,2),images_included=False,protocol='One complex query and one simple catalog reference per pair; all 240 gallery items eligible, no extra distractors. Query-only crops; no ground-truth masks. Category prior used for region selection only. Fixed fusion weights; no tuning.')
    payload=save_outputs(out,queries,gallery,results,rankings,meta,save_images=False);payload['paired']=paired;(out/'results.json').write_text(json.dumps(payload,indent=2));(out/'results.js').write_text('window.FMF_REAL = '+json.dumps(payload,separators=(',',':'))+';\n');(out/'paired.json').write_text(json.dumps(paired,indent=2));
    (out/'manifest.csv').write_bytes((root/'manifest.csv').read_bytes());(out/'provenance.txt').write_bytes((root/'provenance.txt').read_bytes())
    for r in results:print(r['method'],r['view'],round(100*r['top1'],2),round(100*r['top5'],2),round(r['mrr'],3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('../assets/real'));a=p.parse_args();run(a.root,a.out)
