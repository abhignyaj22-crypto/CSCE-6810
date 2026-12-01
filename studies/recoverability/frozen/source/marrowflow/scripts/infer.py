"""Export image-only research predictions from a trusted local fold checkpoint."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from marrowflow.data import ImageGrid, digest, log
from marrowflow.geometry import TissueGraph
from marrowflow.model import MarrowModel


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--image',required=True);p.add_argument('--pixel-um',type=float,required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);cfg=ck['config'];data=cfg['data'];endpoints=data['endpoints']
    if cfg['synthetic']:raise ValueError('Synthetic checkpoint cannot generate human research output')
    # The image-only extractor does not read a molecular panel or manifest.
    src=ImageGrid(data)
    grid,patches=src.tiles(np.load(a.image,mmap_mode='r',allow_pickle=False),a.pixel_um)
    model=MarrowModel(cfg['width'],len(endpoints),**ck['options']);model.load_state_dict(ck['state']);model.to(a.device).eval()
    g=TissueGraph(grid,a.device);gen=torch.Generator(device=a.device).manual_seed(cfg['seed']+1000)
    pred=model.predict(torch.from_numpy(patches).to(a.device),g,cfg['samples'],gen)
    rows=[]
    for v,xy,scale in zip(pred,[grid,np.unique(grid//2,axis=0)],[data['scale_um'],data['scale_um']*2]):
        y=torch.log1p(10000*v[:,:,:-1]).cpu().numpy();lo,mid,hi=np.quantile(y,[.05,.5,.95],axis=0)
        rows.append(pd.DataFrame(dict(grid_x=np.repeat(xy[:,0],len(endpoints)),grid_y=np.repeat(xy[:,1],len(endpoints)),scale=scale,endpoint=np.tile(endpoints,len(xy)),estimate=mid.ravel(),lower=lo.ravel(),upper=hi.ravel())))
    table=pd.concat(rows,ignore_index=True);table.to_csv(out/'estimates.csv',index=False)
    (out/'receipt.json').write_text(json.dumps(dict(image_sha256=digest(a.image),checkpoint_sha256=digest(a.checkpoint),training_patients=ck['train_patients'],pixel_um=a.pixel_um,scope='Research estimates from one fold; intervals uncalibrated; no clinical use'),indent=2));log(f'[inference] rows={len(table)}')

if __name__=='__main__':main()
