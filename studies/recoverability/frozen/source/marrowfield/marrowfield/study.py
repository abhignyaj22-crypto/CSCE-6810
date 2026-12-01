import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from .ingestion import log


def abundance(counts):
    depth=counts.sum(1)
    y=np.log1p(1e4*counts[:,:-1]/np.maximum(depth[:,None],1))
    y[depth==0]=np.nan
    return y


def weighted_median(x,w):
    i=np.argsort(x);return x[i[np.searchsorted(np.cumsum(w[i]),.5*w.sum())]]


def rho(a,b):
    return float(spearmanr(a,b).statistic) if len(a)>2 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan


class BalancedRidge:
    def __init__(self,alpha):
        self.alpha=alpha

    def fit(self,blocks):
        x=np.concatenate([a for a,b,p in blocks]);y=np.concatenate([b for a,b,p in blocks])
        groups=np.concatenate([[p]*len(a) for a,b,p in blocks]);_,inv,n=np.unique(groups,return_inverse=True,return_counts=True)
        w=1/n[inv];w*=len(w)/w.sum()
        self.scale=StandardScaler().fit(x,sample_weight=w)
        self.model=Ridge(alpha=self.alpha).fit(self.scale.transform(x),y,sample_weight=w)
        return self

    def predict(self,x):
        return self.model.predict(self.scale.transform(x))


class RelativeField:
    def __init__(self,alpha):
        self.alpha=alpha

    def fit(self,slides,view,j):
        blocks=[]
        for s in slides:
            x=s.feature_views[view];y=abundance(s.counts)[:,j];ok=np.isfinite(y)
            if ok.sum()<2:continue
            # Center X on image support; measured-only centering here removes the training intercept.
            blocks.append((x[ok]-x[ok].mean(0),y[ok]-y[ok].mean(),s.patient))
        self.model=BalancedRidge(self.alpha).fit(blocks)
        return self

    def predict(self,s,view):
        x=s.feature_views[view]
        return self.model.predict(x-x.mean(0))


def pair_metrics(grid,actual,pred,distances):
    lookup={tuple(g):i for i,g in enumerate(grid)}
    for d in distances:
        pairs=[(i,lookup.get((x+dx,y+dy),-1)) for i,(x,y) in enumerate(grid) for dx,dy in [(d,0),(0,d)]]
        a,b=np.array(pairs).T;ok=(b>=0)&np.isfinite(actual[a])&np.isfinite(actual[np.maximum(b,0)])
        a,b=a[ok],b[ok];dy=actual[a]-actual[b];dp=pred[a]-pred[b]; nonzero=dy!=0
        accuracy=np.mean((np.sign(dp[nonzero])==np.sign(dy[nonzero]))+.5*(dp[nonzero]==0)) if nonzero.any() else np.nan
        yield dict(distance_tiles=d,pairs=len(a),non_tied=int(nonzero.sum()),difference_mae=np.mean(np.abs(dy-dp)) if len(a) else np.nan,concordance=accuracy)


class Study:
    def __init__(self,cfg,out):
        self.cfg=cfg;self.out=out

    def tune(self,slides,view,j):
        groups=np.array([s.patient for s in slides]);errors=[]
        for alpha in self.cfg['alphas']:
            losses={}
            for tr,va in GroupKFold(n_splits=min(3,len(set(groups)))).split(groups,groups,groups):
                m=RelativeField(alpha).fit([slides[i] for i in tr],view,j)
                for i in va:
                    s=slides[i];y=abundance(s.counts)[:,j];ok=np.isfinite(y);p=m.predict(s,view)[ok];y=y[ok]
                    if len(y)>1:losses.setdefault(s.patient,[]).append(np.mean(np.abs((y-y.mean())-(p-p.mean()))))
            errors.append(np.mean([np.mean(v) for v in losses.values()]))
        idx=int(np.argmin(errors));return self.cfg['alphas'][idx],float(errors[idx])

    def run(self,slides,folds):
        rows=[];pairs=[];preds=[];tuning=[]
        for f in folds:
            tr=[s for s in slides if s.patient in f['train']];te=[s for s in slides if s.patient in f['test']]
            log(f'[fold] {f["fold"]} train_groups={len(f["train"])} test_groups={len(f["test"])} train_regions={sum(len(s.grid) for s in tr)}')
            for j,endpoint in enumerate(self.cfg['data']['endpoints']):
                values=[];weights=[]
                for p in f['train']:
                    a=np.concatenate([abundance(s.counts)[:,j] for s in tr if s.patient==p]);a=a[np.isfinite(a)]
                    if len(a):values.extend(a);weights.extend(np.full(len(a),1/len(a)))
                constant=weighted_median(np.asarray(values),np.asarray(weights))
                for view in ['constant',*self.cfg['views']]:
                    if view!='constant':
                        alpha,risk=self.tune(tr,view,j);model=RelativeField(alpha).fit(tr,view,j)
                        tuning.append(dict(fold=f['fold'],endpoint=endpoint,view=view,alpha=alpha,inner_centered_mean_mae=risk))
                        log(f'[fit] endpoint={endpoint} view={view} alpha={alpha} inner_risk={risk:.5f}')
                    for s in te:
                        y=abundance(s.counts)[:,j];ok=np.isfinite(y);r=np.zeros(len(y)) if view=='constant' else model.predict(s,view)
                        p=np.maximum(0,constant+r);v=y[ok];q=r[ok]
                        if not len(v):continue
                        key=dict(patient=s.patient,slide=s.name,fold=f['fold'],endpoint=endpoint,view=view)
                        rows.append(dict(**key,n=len(v),mae=np.mean(np.abs(v-p[ok])),centered_mae=np.mean(np.abs((v-v.mean())-(q-q.mean()))),rho=rho(v,q)))
                        pairs.extend(dict(**key,**a) for a in pair_metrics(s.grid,y,r,self.cfg['distance_tiles']))
                        preds.append(pd.DataFrame(dict(**key,x=s.grid[:,0],y=s.grid[:,1],actual=y,relative=r,predicted=p)))
        m=pd.DataFrame(rows); d=pd.DataFrame(pairs)
        m.to_csv(self.out/'specimen_metrics.csv',index=False);d.to_csv(self.out/'pair_metrics.csv',index=False)
        pd.concat(preds,ignore_index=True).to_csv(self.out/'predictions.csv.gz',index=False)
        pd.DataFrame(tuning).to_csv(self.out/'tuning.csv',index=False)
        for data,keys,name in [(m,['endpoint','view'],'summary'),(d,['endpoint','view','distance_tiles'],'pair_summary')]:
            metrics=[c for c in ['mae','centered_mae','rho','difference_mae','concordance'] if c in data]
            s=data.groupby(keys+['patient'])[metrics].mean().groupby(keys)[metrics].mean();s.to_csv(self.out/(name+'.csv'))
        log(f'[done] specimen_metrics={len(m)} distance_metrics={len(d)} prediction_rows={sum(len(p) for p in preds)}')
