"""Reproduce exported MarrowField metrics and descriptive matched contrasts."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

KEY = ['patient', 'slide', 'fold', 'endpoint', 'view']
REGION = ['patient', 'slide', 'fold', 'endpoint', 'x', 'y']
DISTANCES = (1, 2, 4, 8)


def read_csv(archive, name):
    with archive.open(name) as stream:
        return pd.read_csv(stream, compression='gzip' if name.endswith('.gz') else None)


def concordance(dy, dp):
    ok = dy != 0
    return np.mean((np.sign(dy[ok]) == np.sign(dp[ok])).astype(float) + .5 * (dp[ok] == 0)) if ok.any() else np.nan


def oracle_shrink(dy, dp):
    """Evaluation-only L1-optimal slope in [0,1]; never used for prediction."""
    ok = dp != 0
    if not ok.any():
        return 0.
    ratios, weights = dy[ok] / dp[ok], np.abs(dp[ok])
    order = np.argsort(ratios)
    index = np.searchsorted(np.cumsum(weights[order]), .5 * weights.sum())
    return float(np.clip(ratios[order[index]], 0, 1))


def recompute(frame):
    metrics, pairs, oracle = [], [], []
    for k, g in frame.groupby(KEY, sort=False):
        base = dict(zip(KEY, k))
        g = g.dropna(subset=['actual'])
        actual, relative, absolute = (g[c].to_numpy() for c in ['actual', 'relative', 'predicted'])
        rho = spearmanr(actual, relative).statistic if len(g)>2 and np.ptp(actual)>0 and np.ptp(relative)>0 else np.nan
        metrics.append(dict(**base, n=len(g), mae=np.abs(actual-absolute).mean(), centered_mae=np.abs(actual-actual.mean()-relative+relative.mean()).mean(), rho=rho))
        lookup = {tuple(xy):i for i,xy in enumerate(g[['x','y']].to_numpy())}
        for d in DISTANCES:
            indices = [(i,lookup[(x+dx,y+dy)]) for (x,y),i in lookup.items() for dx,dy in [(d,0),(0,d)] if (x+dx,y+dy) in lookup]
            if not indices:
                pairs.append(dict(**base,distance_tiles=d,pairs=0,non_tied=0,difference_mae=np.nan,concordance=np.nan))
                continue
            a,b=np.asarray(indices).T; dy=actual[a]-actual[b]; dp=relative[a]-relative[b]
            error=np.abs(dy-dp).mean(); baseline=np.abs(dy).mean(); slope=oracle_shrink(dy,dp)
            pairs.append(dict(**base,distance_tiles=d,pairs=len(a),non_tied=int((dy!=0).sum()),difference_mae=error,concordance=concordance(dy,dp)))
            oracle.append(dict(**base,distance_tiles=d,oracle_scale=slope,zero_mae=baseline,raw_mae=error,oracle_mae=np.abs(dy-slope*dp).mean()))
    return pd.DataFrame(metrics),pd.DataFrame(pairs),pd.DataFrame(oracle)


def verify_table(actual, expected, keys):
    a=actual.set_index(keys).sort_index(); b=expected.set_index(keys).sort_index()
    assert a.index.is_unique and b.index.is_unique and a.index.equals(b.index)
    assert set(a.columns)==set(b.columns)
    b=b[a.columns]
    np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12,equal_nan=True)
    return float(np.nanmax(np.abs(a.to_numpy()-b.to_numpy())))


def contrasts(frame, metric, group_cols, rng):
    results=[]
    for key, block in frame.groupby(group_cols):
        if not isinstance(key,tuple): key=(key,)
        wide=block.pivot(index='patient',columns='view',values=metric)
        comparisons=[(v,'constant') for v in wide if v!='constant']+[(a,b) for a,b in [('native_local','reduced_local'),('native_context','reduced_context'),('native_context','native_local'),('native_local','geometry'),('native_context','geometry')] if a in wide and b in wide]
        for model,baseline in comparisons:
            gain=(wide[baseline]-wide[model]).dropna().to_numpy()
            if not len(gain): continue
            draws=rng.choice(gain,(10000,len(gain)),replace=True).mean(1)
            lo,hi=np.quantile(draws,[.025,.975])
            results.append(dict(**dict(zip(group_cols,key)),metric=metric,model=model,baseline=baseline,n=len(gain),mean_gain=gain.mean(),wins=int((gain>0).sum()),lower=lo,upper=hi))
    return pd.DataFrame(results)


def audit(current, previous, out):
    out.mkdir(parents=True,exist_ok=False)
    prefix='runs/human_field/'
    with ZipFile(current) as z:
        f=read_csv(z,prefix+'predictions.csv.gz'); m=read_csv(z,prefix+'specimen_metrics.csv'); d=read_csv(z,prefix+'pair_metrics.csv')
        summary=read_csv(z,prefix+'summary.csv'); pair_summary=read_csv(z,prefix+'pair_summary.csv')
        folds=json.loads(z.read(prefix+'folds.json')); receipt=json.loads(z.read(prefix+'receipt.json'))
        assert hashlib.sha256(z.read('configs/human.yaml')).hexdigest()==receipt['input_sha256']['config']
        assert hashlib.sha256(z.read(prefix+'folds.json')).hexdigest()==receipt['input_sha256']['folds']
    assert not f.duplicated(REGION+['view']).any()
    assert (f.groupby(REGION).size()==6).all()
    assert (f.groupby(REGION).actual.nunique(dropna=False)==1).all()
    assert np.isfinite(f[['relative','predicted']]).all().all()
    groups=set(f.patient); seen=[]
    for fold in folds:
        tr,te=set(fold['train']),set(fold['test']); assert not tr&te and tr|te==groups
        assert set(f.loc[f.fold==fold['fold'],'patient'])==te
        seen.extend(te)
    assert sorted(seen)==sorted(groups)
    print(f'[input] records={len(f)} measured={f.actual.notna().sum()} groups={len(groups)}',flush=True)
    with ZipFile(previous) as z:
        prev=read_csv(z,'logs_results_marrow_/runs/human_exploratory/predictions.csv.gz')
        old=prev[(prev.scale==128)&(prev.variant=='ridge_geometry')][REGION+['actual']]
        new=f[f.view=='constant'][REGION+['actual']]
        err=verify_table(new,old,REGION)
        assert json.loads(z.read('logs_results_marrow_/runs/human_exploratory/folds.json'))==folds
    print(f'[matched] prior target rows={len(new)} max_abs_error={err:.3g}',flush=True)
    rm,rd,ro=recompute(f)
    checks={'specimen_max_error':verify_table(rm,m,KEY),'pair_max_error':verify_table(rd,d,KEY+['distance_tiles'])}
    sm=rm.groupby(['endpoint','view'])[['mae','centered_mae','rho']].mean().reset_index()
    sd=rd.groupby(['endpoint','view','distance_tiles'])[['difference_mae','concordance']].mean().reset_index()
    checks['summary_max_error']=verify_table(sm,summary,['endpoint','view'])
    checks['pair_summary_max_error']=verify_table(sd,pair_summary,['endpoint','view','distance_tiles'])
    rng=np.random.default_rng(7)
    c=pd.concat([contrasts(rm,k,['endpoint'],rng) for k in ['mae','centered_mae']]+[contrasts(rd,'difference_mae',['endpoint','distance_tiles'],rng)],ignore_index=True)
    ro.to_csv(out/'oracle_specimen.csv',index=False)
    r=ro.groupby(['endpoint','view','distance_tiles'])[['oracle_scale','zero_mae','raw_mae','oracle_mae']].mean().reset_index()
    r.to_csv(out/'oracle_summary.csv',index=False)
    c.to_csv(out/'contrasts.csv',index=False)
    sm.to_csv(out/'summary.csv',index=False);sd.to_csv(out/'pair_summary.csv',index=False)
    receipt={'records':len(f),'measured':int(f.actual.notna().sum()),'matched_prior_target_rows':len(new),'prior_target_max_error':err,'specimen_groups':len(rm),'pair_groups':len(rd),'checks':checks,'scope':'Export verification only. Bootstrap intervals descriptive conditional on existing OOF predictions; oracle scaling uses test outcomes and is not deployable.'}
    (out/'audit.json').write_text(json.dumps(receipt,indent=2)); print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('current',type=Path);p.add_argument('previous',type=Path);p.add_argument('out',type=Path);a=p.parse_args();audit(a.current,a.previous,a.out)
