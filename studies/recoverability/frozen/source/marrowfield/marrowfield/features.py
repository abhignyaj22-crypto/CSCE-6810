from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from .ingestion import XeniumSource, digest, log


@dataclass
class FieldSlide:
    patient: str
    name: str
    grid: np.ndarray
    counts: np.ndarray
    native: np.ndarray
    reduced: np.ndarray

    @cached_property
    def feature_views(self):
        lookup = {tuple(v): i for i, v in enumerate(self.grid)}
        neighbors = np.array([[lookup.get((x+dx,y+dy),i) for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]] for i,(x,y) in enumerate(self.grid)])
        degree = (neighbors != np.arange(len(self.grid))[:,None]).mean(1)
        xy = self.grid.astype(float)
        geometry = np.column_stack([(xy-xy.mean(0))/(xy.std(0)+1), degree])
        result = {'geometry': geometry}
        for name, h in [('reduced',self.reduced),('native',self.native)]:
            def diffuse(x):
                return .5*x+.5*x[neighbors].mean(1)
            p1 = diffuse(h)
            p4 = diffuse(diffuse(diffuse(p1)))
            result[name+'_local'] = np.column_stack([geometry,h])
            result[name+'_context'] = np.column_stack([geometry,h,h-p1,p1-p4,p4])
        return result


class TextureEncoder:
    def __init__(self, scales):
        self.scales = scales

    def describe(self, tile, pixel):
        result = []
        for part in [tile,*[p for row in np.array_split(tile,2,axis=0) for p in np.array_split(row,2,axis=1)]]:
            f = [part.mean(),part.std(),*np.quantile(part,[.1,.5,.9]),(part>.15).mean()]
            for s in self.scales:
                a = gaussian_filter(part,s/pixel)
                f.extend([a.std(),np.sqrt(np.mean((part-a)**2))])
            result.append(f)
        a = np.asarray(result)
        return np.r_[a[0],a[1:].mean(0),a[1:].std(0)]

    def pair(self, tile, pixel, scale):
        z = zoom(tile,(64/tile.shape[0],64/tile.shape[1]),order=1)
        return self.describe(tile,pixel),self.describe(z,scale/64)


class NativeGrid:
    def __init__(self,cfg):
        self.cfg = cfg
        self.encoder = TextureEncoder(cfg['texture_scales_um'])

    def extract(self,image,pixel):
        if image.ndim != 2 or not np.isfinite(pixel) or pixel<=0:
            raise ValueError('Invalid image calibration')
        c=self.cfg; scale=c['scale_um']
        stride=max(1,int(np.sqrt(image.size/200000)))
        lo,hi=np.quantile(np.asarray(image[::stride,::stride],float),[.01,.995])
        if not np.isfinite([lo,hi]).all() or hi<=lo:
            raise ValueError('Degenerate image normalization')
        nx,ny=np.floor(np.array(image.shape[::-1])*pixel/scale).astype(int)
        grid=[]; native=[]; reduced=[]
        log(f'[image:start] shape={image.shape} pixel_um={pixel} candidate_tiles={nx*ny}')
        for y in range(ny):
            for x in range(nx):
                x0,x1=np.rint(np.array([x,x+1])*scale/pixel).astype(int)
                y0,y1=np.rint(np.array([y,y+1])*scale/pixel).astype(int)
                tile=np.clip((image[y0:y1,x0:x1].astype(np.float32)-lo)/(hi-lo),0,1)
                if min(tile.shape)<8 or not np.isfinite(tile).all():
                    raise ValueError('Invalid tile')
                if (tile>c['signal_threshold']).mean()<c['min_signal_fraction']:
                    continue
                a,b=self.encoder.pair(tile,pixel,scale)
                grid.append((x,y)); native.append(a); reduced.append(b)
        if not grid:
            raise ValueError('No eligible image support')
        result=tuple(np.asarray(a) for a in (grid,native,reduced))
        log(f'[image:end] eligible={len(grid)} excluded={nx*ny-len(grid)} feature_shape={result[1].shape} native_pixel_um={pixel:.5f} reduced_pixel_um={scale/64:.5f}')
        return result


class HumanSource(XeniumSource):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.grid=NativeGrid(cfg)

    def read(self,row,base):
        paths={k:base/row[k] for k in ('image','matrix','cells')}
        for key,p in paths.items():
            sha=digest(p)
            if row.get('sha256',{}).get(key)!=sha:
                raise ValueError(f'Checksum mismatch: {p}')
            log(f'[input] {key} bytes={p.stat().st_size} sha256={sha}')
        grid,native,reduced=self.grid.extract(np.load(paths['image'],mmap_mode='r',allow_pickle=False),float(row['pixel_um']))
        counts=self.pool(paths['matrix'],paths['cells'],grid,np.asarray(row['origin_um'],float))
        if not np.isfinite(native).all() or not np.isfinite(reduced).all() or (counts<0).any():
            raise ValueError('Invalid features or counts')
        log(f'[slide] {row["slide"]} counts={counts.shape} measured={(counts.sum(1)>0).sum()}')
        return FieldSlide(str(row['patient']),str(row['slide']),grid,counts,native,reduced)


class SyntheticFieldSource:
    def __init__(self,cfg,seed):
        self.cfg=cfg; self.seed=seed

    def load(self):
        rng=np.random.default_rng(self.seed); enc=TextureEncoder(self.cfg['texture_scales_um']); side=256
        grid=np.array([(x,y) for y in range(5) for x in range(5)])
        yy,xx=np.indices((side,side)); k=len(self.cfg['endpoints'])
        for j in range(6):
            a=[];b=[]; counts=[]; offset=rng.normal(0,.4)
            for x,y in grid:
                z=np.sin(x/2)+np.cos(y/2)+rng.normal(0,.2)
                img=np.clip(.45+.18*np.sin(xx*(.5+.1*z))+.15*np.cos(yy*.4)+rng.normal(0,.05,(side,side)),0,1)
                u,v=enc.pair(img,.5,128);a.append(u);b.append(v)
                logits=np.r_[np.full(k,-3)+z*np.linspace(.7,-.7,k)+offset,0.]
                p=np.exp(logits); counts.append(rng.multinomial(1000,p/p.sum()))
            counts=np.asarray(counts); counts[0]=0
            yield FieldSlide(f'P{j}',f'S{j}',grid.copy(),counts,np.asarray(a),np.asarray(b))
