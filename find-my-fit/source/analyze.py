"""Generate figures and paired identity-bootstrap analysis from saved evaluation output."""
import json,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--assets',type=Path,default=Path('../assets'));a=ap.parse_args();out=a.assets;data=json.loads((out/'results.json').read_text());r=data['rankings'];methods=['HSV','HOG','CNN','Fusion'];views=['full','crop','mask'];rng=np.random.default_rng(566);pairs=[]
    for m in methods:
        for v in ['crop','mask']:
            full=r[m+'/full'];other=r[m+'/'+v];assert [x['query'] for x in full]==[x['query'] for x in other];ids=np.array([x['identity'] for x in full]);x=np.array([a['rank']==1 for a in full]);y=np.array([a['rank']==1 for a in other]);d=y.astype(int)-x.astype(int);groups=[np.where(ids==i)[0] for i in np.unique(ids)];bs=[]
            for _ in range(2000):bs.append(d[np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))])].mean())
            pairs.append({'method':m,'view':v,'delta':float(d.mean()),'ci95':[float(t) for t in np.percentile(bs,[2.5,97.5])],'corrected':int((~x&y).sum()),'regressed':int((x&~y).sum())})
    recovery=next(i for i,x in enumerate(r['Fusion/full']) if x['rank']>5 and r['Fusion/mask'][i]['rank']==1);failure=next(i for i,x in enumerate(r['Fusion/mask']) if x['rank']>1)
    analysis={'paired':pairs,'recovery_query':r['Fusion/full'][recovery]['query'],'failure_query':r['Fusion/mask'][failure]['query']};(out/'analysis.json').write_text(json.dumps(analysis,indent=2));(out/'analysis.js').write_text('window.FMF_ANALYSIS = '+json.dumps(analysis)+';');
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.facecolor':'white','figure.facecolor':'white','text.color':'#1c302c','axes.labelcolor':'#1c302c','xtick.color':'#1c302c','ytick.color':'#1c302c'});d={(r['method'],r['view']):r for r in data['results']};colors=['#A6A8A2','#749C8D','#17634E'];x=np.arange(4);fig,ax=plt.subplots(figsize=(10,4.7));
    for j,v in enumerate(views):
        vals=[100*d[m,v]['top1'] for m in methods];bars=ax.bar(x+(j-1)*.23,vals,.22,color=colors[j],label=v.capitalize());ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set_xticks(x,methods);ax.set_ylim(0,112);ax.set_ylabel('Top-1 accuracy (%)');ax.set_yticks(range(0,101,20));ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True);ax.legend(frameon=False,ncol=3,loc='upper left');fig.tight_layout();fig.savefig(out/'top1.png',dpi=200,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.3));groups=['low','medium','high'];
    for j,v in enumerate(views):ax.plot(groups,[100*d['Fusion',v]['by_group'][g]['top1'] for g in groups],marker='o',linewidth=2.8,color=colors[j],label=v.capitalize())
    ax.set_ylim(0,105);ax.set_ylabel('Fusion Top-1 accuracy (%)');ax.set_xlabel('Synthetic query difficulty');ax.grid(axis='y',alpha=.18);ax.legend(frameon=False,ncol=3,loc='lower left');fig.tight_layout();fig.savefig(out/'difficulty.png',dpi=200,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.6));ax.plot([x['epoch'] for x in data['training']],[x['loss'] for x in data['training']],color='#17634E',marker='o');ax.set(xlabel='Epoch',ylabel='Training cross-entropy');ax.grid(alpha=.18);fig.tight_layout();fig.savefig(out/'training.png',dpi=170,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
