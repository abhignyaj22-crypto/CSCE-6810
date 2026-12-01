import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
import torch

from .data import log
from .geometry import TissueGraph
from .model import MarrowModel


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def target(counts):
    depth=counts.sum(1,keepdims=True)
    p=np.divide(counts[:,:-1],depth,out=np.full(counts[:,:-1].shape,np.nan),where=depth>0)
    return np.log1p(10000*p)


def weighted_median(values, weights):
    order=np.argsort(values); v=values[order]; w=weights[order]
    return v[np.searchsorted(w.cumsum(),w.sum()/2)]


def rank(y,p):
    if len(y)<3 or np.ptp(y)==0 or np.ptp(p)==0:
        return np.nan
    return float(spearmanr(y,p).statistic)


def baseline_features(s):
    g=TissueGraph(s.grid)
    x=s.patches.reshape(len(s.grid),4,-1)
    z=np.concatenate([x.mean(2),x.std(2),np.quantile(x,.9,axis=2)],1).astype(np.float32)
    h=torch.from_numpy(z)
    return np.concatenate([g.geometry.numpy(),z,g.diffuse(h).numpy(),g.coarse_context(h).numpy()],1)


class Study:
    def __init__(self,cfg,out):
        self.cfg,self.out=cfg,Path(out)
        self.device=cfg.get('device','cpu'); self.seed=cfg['seed']; self.endpoints=cfg['data']['endpoints']
        self.out.mkdir(parents=True,exist_ok=False)

    def run(self,slides):
        groups=np.array([s.patient for s in slides]); patients=np.unique(groups)
        if len(patients)<3: raise ValueError('Need at least three verified independent patients')
        log(f'[study] specimens={len(slides)}, groups={len(patients)}, regions={sum(len(s.grid) for s in slides)}, variants={list(self.cfg["variants"])}')
        folds=GroupKFold(n_splits=min(len(patients),self.cfg['folds']))
        rows=[]; assignments=[]
        for fold,(train,test) in enumerate(folds.split(slides,groups=groups)):
            assert not set(groups[train])&set(groups[test])
            tr=[slides[i] for i in train]; te=[slides[i] for i in test]
            log(f'[fold {fold}] train={sorted(set(groups[train]))}, heldout={sorted(set(groups[test]))}, train_regions={sum(len(s.grid) for s in tr)}, test_regions={sum(len(s.grid) for s in te)}')
            assignments.append(dict(fold=fold,train=sorted(set(groups[train])),test=sorted(set(groups[test]))))
            rows.extend(self.baselines(tr,te,fold))
            for name,options in self.cfg['variants'].items():
                rows.extend(self.fit_model(name,options,tr,te,fold))
        frame=pd.concat(rows,ignore_index=True)
        frame.to_csv(self.out/'predictions.csv.gz',index=False,compression='gzip')
        (self.out/'folds.json').write_text(json.dumps(assignments,indent=2))
        self.evaluate(frame)
        log(f'[done] predictions={len(frame)}, patients={len(patients)}, output={self.out}')

    def baselines(self,tr,te,fold):
        x=np.concatenate([baseline_features(s) for s in tr]); y=np.concatenate([target(s.counts) for s in tr]); g=np.concatenate([[s.patient]*len(s.grid) for s in tr]); ok=np.isfinite(y).all(1)
        x,y,g=x[ok],y[ok],g[ok]; _,inv,n=np.unique(g,return_inverse=True,return_counts=True); w=1/n[inv]; w/=w.mean()
        med=np.array([weighted_median(y[:,j],w) for j in range(y.shape[1])])
        out=[]
        for name,cols in [('ridge_geometry',slice(0,3)),('ridge_morphology',slice(None))]:
            z=x[:,cols]; scaler=StandardScaler().fit(z,sample_weight=w); model=Ridge(alpha=self.cfg['ridge_alpha']).fit(scaler.transform(z),y,sample_weight=w)
            for s in te:
                pred=np.clip(model.predict(scaler.transform(baseline_features(s)[:,cols])),0,np.log1p(10000))
                out.append(self.frame(s,fold,name,pred[None],self.cfg['data']['scale_um']))
        for s in te:
            out.append(self.frame(s,fold,'median',np.broadcast_to(med,(1,len(s.grid),len(med))),self.cfg['data']['scale_um']))
        # Coarse constant is fitted against its own pooled target, not fine-cell medians.
        cy=[]; cg=[]
        for s in tr:
            c,_,complete=self.coarse(s); v=target(c); v[~complete]=np.nan; cy.append(v); cg.extend([s.patient]*len(v))
        cy=np.concatenate(cy); cg=np.array(cg); ok=np.isfinite(cy).all(1); cy,cg=cy[ok],cg[ok]
        _,inv,n=np.unique(cg,return_inverse=True,return_counts=True); cw=1/n[inv]
        if len(cy):
            cm=np.array([weighted_median(cy[:,j],cw) for j in range(cy.shape[1])])
            for s in te:
                c,_,_=self.coarse(s); out.append(self.frame(s,fold,'median',np.broadcast_to(cm,(1,len(c),len(cm))),2*self.cfg['data']['scale_um']))
        return out

    @staticmethod
    def coarse(s):
        graph=TissueGraph(s.grid); c=graph.pool(torch.from_numpy(s.counts)).numpy(); grid=np.unique(s.grid//2,axis=0)
        complete=graph.pool(torch.from_numpy((s.counts.sum(1)==0).astype(np.int64))[:,None]).numpy()[:,0]==0
        return c,grid,complete

    def fit_model(self,name,options,tr,te,fold):
        seed_all(self.seed+fold)
        model=MarrowModel(self.cfg['width'],len(self.endpoints),**options).to(self.device)
        optim=torch.optim.AdamW(model.parameters(),lr=self.cfg['lr'],weight_decay=self.cfg['weight_decay'])
        train={s.name:(torch.from_numpy(s.patches).to(self.device),TissueGraph(s.grid,self.device),torch.from_numpy(s.counts).float().to(self.device)) for s in tr}
        gp={p:[s for s in tr if s.patient==p] for p in sorted({s.patient for s in tr})}
        rng=np.random.default_rng(self.seed+fold)
        log(f'[fit {name}] parameters={sum(p.numel() for p in model.parameters())}, epochs={self.cfg["epochs"]}')
        for epoch in range(self.cfg['epochs']):
            model.train(); losses=[]; details=[]
            for p in rng.permutation(list(gp)):
                s=gp[p][rng.integers(len(gp[p]))]; x,g,c=train[s.name]
                optim.zero_grad(set_to_none=True); loss,detail=model.loss(x,g,c)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training objective')
                loss.backward(); grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(grad): raise FloatingPointError('Nonfinite gradient')
                optim.step(); losses.append(float(loss.detach())); details.append(detail)
            if epoch==0 or (epoch+1)%self.cfg['log_every']==0 or epoch+1==self.cfg['epochs']:
                d={k:round(float(np.mean([r[k] for r in details])),5) for k in details[0]}; log(f'[epoch {epoch+1}/{self.cfg["epochs"]} {name}] loss={np.mean(losses):.5f}, terms={d}, patient_steps={len(losses)}')
        model.eval(); gen=torch.Generator(device=self.device).manual_seed(self.seed+1000+fold)
        ckpt=self.out/f'fold{fold}_{name}.pt'; torch.save(dict(state=model.state_dict(),options=options,config=self.cfg,train_patients=sorted(gp)),ckpt)
        out=[]
        for s in te:
            x=torch.from_numpy(s.patches).to(self.device); g=TissueGraph(s.grid,self.device)
            p,q=model.predict(x,g,self.cfg['samples'],gen)
            for arr,scale in [(p,self.cfg['data']['scale_um']),(q,2*self.cfg['data']['scale_um'])]:
                draws=torch.log1p(10000*arr[:,:,:-1]).cpu().numpy()
                if not np.isfinite(draws).all(): raise FloatingPointError('Nonfinite predictions')
                log(f'[predict {name}] {s.name}, scale={scale}, samples={draws.shape}, range=({draws.min():.4g},{draws.max():.4g})')
                out.append(self.frame(s,fold,name,draws,scale))
        return out

    def frame(self,s,fold,name,draws,scale):
        if scale==self.cfg['data']['scale_um']:
            c,grid=s.counts,s.grid; complete=np.ones(len(grid),bool)
        else: c,grid,complete=self.coarse(s)
        y=target(c); y[~complete]=np.nan
        median=np.median(draws,axis=0); lower,upper=np.quantile(draws,[.05,.95],axis=0)
        if len(draws)>1:
            # Empirical CRPS, computed by order statistics instead of a quadratic pairwise array.
            d=np.sort(draws,axis=0); m=len(d); coeff=(2*np.arange(1,m+1)-m-1)[:,None,None]
            crps=np.abs(d-y).mean(0)-(coeff*d).sum(0)/m**2
        else: crps=np.abs(median-y)
        return pd.DataFrame(dict(patient=s.patient,slide=s.name,fold=fold,variant=name,scale=scale,x=np.repeat(grid[:,0],len(self.endpoints)),y=np.repeat(grid[:,1],len(self.endpoints)),endpoint=np.tile(self.endpoints,len(grid)),actual=y.ravel(),predicted=median.ravel(),lower=lower.ravel(),upper=upper.ravel(),crps=crps.ravel(),samples=len(draws)))

    def evaluate(self,frame):
        metrics=[]
        for (p,s,v,scale,e),a in frame.dropna(subset=['actual']).groupby(['patient','slide','variant','scale','endpoint']):
            y=a.actual.to_numpy(); z=a.predicted.to_numpy()
            metrics.append(dict(patient=p,slide=s,variant=v,scale=scale,endpoint=e,n=len(y),mae=np.abs(y-z).mean(),centered_mae=np.abs((y-np.median(y))-(z-np.median(z))).mean(),rho=rank(y,z),crps=a.crps.mean(),coverage=((y>=a.lower)&(y<=a.upper)).mean() if a.samples.iloc[0]>1 else np.nan,width=(a.upper-a.lower).mean() if a.samples.iloc[0]>1 else np.nan))
        displacement=[]
        for (p,s,v,scale,e),a in frame.dropna(subset=['actual']).groupby(['patient','slide','variant','scale','endpoint']):
            lookup={(int(x),int(y)):i for i,(x,y) in enumerate(zip(a.x,a.y))}
            for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(4,0),(-4,0),(0,4),(0,-4)]:
                left=[];right=[]
                for (x,y),i in lookup.items():
                    j=lookup.get((x+dx,y+dy))
                    if j is not None:left.append(i);right.append(j)
                if len(left)<3: continue
                y=a.actual.to_numpy()[left];pred=a.predicted.to_numpy();aligned=rank(y,pred[left]);shifted=rank(y,pred[right])
                displacement.append(dict(patient=p,slide=s,variant=v,scale=scale,endpoint=e,dx_um=dx*scale,dy_um=dy*scale,n=len(left),rho_aligned=aligned,rho_displaced=shifted,gain=aligned-shifted))
        pd.DataFrame(displacement).to_csv(self.out/'displacement.csv',index=False)
        m=pd.DataFrame(metrics); m.to_csv(self.out/'specimen_metrics.csv',index=False)
        pm=m.groupby(['patient','variant','scale','endpoint'],as_index=False)[['mae','centered_mae','rho','crps','coverage','width']].mean(); pm.to_csv(self.out/'patient_metrics.csv',index=False)
        summary=pm.groupby(['variant','scale','endpoint'])[['mae','centered_mae','rho','crps','coverage','width']].mean().reset_index(); summary.to_csv(self.out/'summary.csv',index=False)
        gains=[]; rng=np.random.default_rng(self.seed)
        for (scale,e),g in pm.groupby(['scale','endpoint']):
            piv=g.pivot(index='patient',columns='variant',values='mae')
            for ref in ['median','ridge_geometry','ridge_morphology','geometry','local','joint','joint_align','shifted']:
                if ref not in piv: continue
                for v in piv:
                    if v==ref: continue
                    d=(piv[ref]-piv[v]).dropna().to_numpy(); n=len(d)
                    if not n: continue
                    bs=rng.choice(d,(self.cfg['bootstrap'],n),replace=True).mean(1)
                    gains.append(dict(scale=scale,endpoint=e,reference=ref,variant=v,n=n,mean_gain=d.mean(),positive=int((d>0).sum()),conditional_bootstrap_low=np.quantile(bs,.025),conditional_bootstrap_high=np.quantile(bs,.975),scope='descriptive OOF; not independent confirmation'))
        pd.DataFrame(gains).to_csv(self.out/'paired_gains.csv',index=False)
        log(f'[evaluate] measured_rows={frame.actual.notna().sum()}, specimen_metrics={len(m)}, paired_contrasts={len(gains)}')
