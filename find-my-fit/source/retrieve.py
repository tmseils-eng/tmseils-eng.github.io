"""Search the bundled synthetic catalog with any local image using actual feature extraction."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from experiment import CNN,item,render,get_view,hsv,hog,cnn_features,fuse,letterbox

def main():
    p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--assets',type=Path,default=Path('../assets'));p.add_argument('--method',choices=['HSV','HOG','CNN','Fusion'],default='Fusion');p.add_argument('--bbox',nargs=4,type=int,metavar=('X0','Y0','X1','Y1'));p.add_argument('--top',type=int,default=5);a=p.parse_args();data=json.loads((a.assets/'results.json').read_text());meta=data['meta'];seed=meta['seed'];im=np.asarray(Image.open(a.image).convert('RGB'))
    view='full'
    if a.bbox:
        x,y,x1,y1=a.bbox
        if not(0<=x<x1<=im.shape[1] and 0<=y<y1<=im.shape[0]):raise SystemExit('Bounding box outside image')
        im=im[y:y1,x:x1];view='crop'
    images=[letterbox(im)]+[get_view(render(item(i,seed+200000,'test'),seed+300000+i,'catalog',f'g{i:03}'),view) for i in range(meta['gallery'])];parts={}
    if a.method in ['HSV','Fusion']:parts['HSV']=np.stack([hsv(x) for x in images])
    if a.method in ['HOG','Fusion']:parts['HOG']=np.stack([hog(x) for x in images])
    if a.method in ['CNN','Fusion']:
        torch.set_num_threads(4);ck=torch.load(a.assets/'cnn.pt',map_location='cpu',weights_only=True);model=CNN(ck['n_classes']);model.load_state_dict(ck['state_dict']);parts['CNN']=cnn_features(model.eval(),images,'cpu')
    features=fuse([parts[k] for k in ['HSV','HOG','CNN']],[.35,.25,.40]) if a.method=='Fusion' else parts[a.method];scores=features[1:]@features[0];order=np.argsort(-scores,kind='stable')[:a.top]
    for rank,i in enumerate(order,1):print(f'{rank}. {data["gallery"][i]["name"]:35} similarity={scores[i]:.4f}  {a.assets}/images/g{i:03}_{view}.jpg')
    print('Similarity is not a calibrated probability; catalog contains only synthetic garments.')
if __name__=='__main__':main()
