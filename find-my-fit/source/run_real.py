"""Evaluate genuine consumer-to-shop garment retrieval using DeepFashion2 validation data.
Official pairing rule: same positive style number and pair_id. A category filter avoids
ambiguous multi-garment full-image comparisons; one shop reference per identity.
No dataset download or redistribution is performed by this script.
"""
import argparse,json,random,time,platform
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import torch
from experiment import Record,VIEWS,get_view,hsv,hog,unit,fuse,evaluate,save_outputs


def collect(root,category,limit,max_queries,seed):
    ann=root/'annos';images=root/'image'
    if not ann.is_dir() or not images.is_dir():raise SystemExit('Expected VAL_ROOT/annos/*.json and VAL_ROOT/image/*.jpg. See README.')
    files={p.stem:p for p in sorted(images.iterdir()) if p.suffix.lower() in {'.jpg','.jpeg','.png'}}
    pairs=defaultdict(lambda: {'shop':[],'user':[]})
    for p in sorted(ann.glob('*.json')):
        if p.stem not in files:continue
        data=json.loads(p.read_text());source=data.get('source');pair=data.get('pair_id')
        if source not in ('shop','user') or pair is None:continue
        # One selected garment per image in the requested category. Exclude ambiguous images.
        candidates=[(k,v) for k,v in data.items() if k.startswith('item') and isinstance(v,dict) and v.get('category_id')==category and v.get('style',0)>0 and v.get('bounding_box') and v.get('segmentation')]
        if len(candidates)!=1:continue
        k,v=candidates[0];identity=f'{pair}:{v["style"]}';pairs[identity][source].append((files[p.stem],k,v))
    eligible=sorted(k for k,v in pairs.items() if v['shop'] and v['user']);rng=random.Random(seed);rng.shuffle(eligible);eligible=eligible[:limit];q=[];g=[]
    for i,k in enumerate(eligible):
        v=pairs[k];shops=v['shop'][:];users=v['user'][:];rng.shuffle(shops);rng.shuffle(users)
        gallery=load_record(shops[0],k,f'g{i:04}', 'catalog')
        queries=[load_record(x,k,f'q{i:04}_{j}',f'occlusion-{x[2].get("occlusion","unknown")}') for j,x in enumerate(users[:max_queries])]
        if gallery is None:continue
        queries=[x for x in queries if x is not None]
        if not queries:continue
        g.append(gallery);q.extend(queries)
    if len(g)<5:raise SystemExit('Fewer than five valid paired identities. Check the validation data and category.')
    return q,g,len(eligible)


def load_record(entry,identity,key,group):
    path,_,a=entry
    try:
        image=np.asarray(Image.open(path).convert('RGB'));h,w=image.shape[:2];mask=np.zeros((h,w),np.uint8)
        for poly in a['segmentation']:
            xy=np.asarray(poly,dtype=float).reshape(-1,2)
            if len(xy)>=3:cv2.fillPoly(mask,[np.round(xy).astype(np.int32)],255)
        x0,y0,x1,y1=map(int,a['bounding_box']);x0=max(0,x0);y0=max(0,y0);x1=min(w,x1+1);y1=min(h,y1+1)
        if x1<=x0 or y1<=y0 or not mask.any():return None
        scale=min(1,512/max(w,h))
        if scale<1:
            sz=(max(1,round(w*scale)),max(1,round(h*scale)));image=cv2.resize(image,sz,interpolation=cv2.INTER_AREA);mask=cv2.resize(mask,sz,interpolation=cv2.INTER_NEAREST);x0,y0=int(x0*scale),int(y0*scale);x1,y1=min(sz[0],int(np.ceil(x1*scale))),min(sz[1],int(np.ceil(y1*scale)))
        return Record(key,identity,identity,image,mask,(x0,y0,x1,y1),group)
    except (OSError,ValueError,TypeError,KeyError) as e:
        print(f'Skipping {path.name}: {e}');return None


def model_features(method,device):
    from torchvision import transforms,models
    if method=='MobileNetV3':
        weights=models.MobileNet_V3_Small_Weights.DEFAULT;model=models.mobilenet_v3_small(weights=weights);model.classifier=torch.nn.Identity();transform=weights.transforms()
    elif method=='DINOv2':
        model=torch.hub.load('facebookresearch/dinov2','dinov2_vits14',trust_repo=True);transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    else:raise ValueError(method)
    model=model.to(device).eval()
    def extract(images):
        parts=[]
        with torch.inference_mode():
            for i in range(0,len(images),32):
                x=torch.stack([transform(Image.fromarray(im)) for im in images[i:i+32]]).to(device);parts.append(model(x).cpu().numpy())
        return unit(np.concatenate(parts))
    return extract


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path,help='Extracted DeepFashion2 validation directory');p.add_argument('--out',type=Path,default=Path('../assets/real'));p.add_argument('--category',type=int,default=1);p.add_argument('--identities',type=int,default=100);p.add_argument('--max-queries',type=int,default=2);p.add_argument('--seed',type=int,default=566);p.add_argument('--methods',nargs='+',choices=['HSV','HOG','MobileNetV3','DINOv2'],default=['HSV','HOG','MobileNetV3','DINOv2']);p.add_argument('--publish-images',action='store_true',help='Only use if you have permission to publish dataset photographs');a=p.parse_args();start=time.perf_counter();torch.set_num_threads(min(4,torch.get_num_threads()));cv2.setNumThreads(1);device='cuda' if torch.cuda.is_available() else 'cpu';q,g,n=collect(a.root,a.category,a.identities,a.max_queries,a.seed);print(f'Loaded {len(q)} queries / {len(g)} catalog identities');methods={}
    for method in dict.fromkeys(a.methods):
        if method=='HSV':methods[method]=lambda images:np.stack([hsv(x) for x in images])
        elif method=='HOG':methods[method]=lambda images:np.stack([hog(x) for x in images])
        else:methods[method]=model_features(method,device)
    features=[]
    for v in VIEWS:
        qi=[get_view(r,v,224) for r in q];gi=[get_view(r,v,224) for r in g];emb={}
        for method,extract in methods.items():
            print('Extracting',method,v,flush=True);emb[method]=(extract(qi),extract(gi));features.append((v,method,*emb[method]))
        deep='DINOv2' if 'DINOv2' in emb else 'MobileNetV3' if 'MobileNetV3' in emb else None
        if deep and 'HSV' in emb and 'HOG' in emb:
            names=['HSV','HOG',deep];weights=[.35,.25,.4];features.append((v,'Fusion-'+deep,fuse([emb[n][0] for n in names],weights),fuse([emb[n][1] for n in names],weights)))
    results,rankings=evaluate(features,q,g);meta={'dataset':'DeepFashion2 validation subset','category':a.category,'seed':a.seed,'eligible_sampled':n,'gallery':len(g),'queries':len(q),'max_queries_per_identity':a.max_queries,'device':device,'torch':torch.__version__,'python':platform.python_version(),'seconds':round(time.perf_counter()-start,2),'images_included':a.publish_images,'note':'Subset protocol, not official leaderboard metric. Oracle annotations. Positive pair_id + style > 0; one catalog image per identity; frozen pretrained features, no test tuning.'};data=save_outputs(a.out,q,g,results,rankings,meta,save_images=a.publish_images);(a.out/'results.js').write_text('window.FMF_REAL = '+json.dumps(data,separators=(',',':'))+';\n');print('Saved',a.out/'metrics.csv')
if __name__=='__main__':main()
