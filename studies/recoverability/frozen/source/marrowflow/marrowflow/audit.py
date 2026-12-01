import numpy as np
import pandas as pd
from .data import digest, log


def verify_frozen_counts(slides, path, endpoints):
    expected=pd.read_csv(path,dtype={'slide':str,'patient':str})
    rows=[]
    for s in slides:
        for i,e in enumerate(endpoints):
            rows.append(pd.DataFrame(dict(slide=s.name,patient=s.patient,grid_x=s.grid[:,0],grid_y=s.grid[:,1],endpoint=e,depth=s.counts.sum(1),target_transcripts=s.counts[:,i])))
    keys=['slide','patient','grid_x','grid_y','endpoint'];cols=['depth','target_transcripts']
    actual=pd.concat(rows,ignore_index=True)
    expected=expected[keys+cols].sort_values(keys).reset_index(drop=True);actual=actual[keys+cols].sort_values(keys).reset_index(drop=True)
    if len(actual)!=len(expected) or actual.duplicated(keys).any() or expected.duplicated(keys).any() or not actual[keys].equals(expected[keys]) or not np.array_equal(actual[cols].to_numpy(),expected[cols].to_numpy()):
        raise ValueError('Frozen support, identities or counts differ; no matched Phase 10 claim')
    log(f'[frozen] matched {len(actual)} endpoint rows; reference_sha256={digest(path)}')


def split_repeatability(slides, endpoints, scale, seed, repeats=10):
    from scipy.stats import spearmanr
    from .study import target, Study
    rng=np.random.default_rng(seed); rows=[]
    for s in slides:
        for c,sz in [(s.counts,scale),(Study.coarse(s)[0],2*scale)]:
            complete=np.ones(len(c),bool) if sz==scale else Study.coarse(s)[2]
            for r in range(repeats):
                a=rng.binomial(c,.5); b=c-a; ya,yb=target(a),target(b)
                for j,e in enumerate(endpoints):
                    ok=complete&np.isfinite(ya[:,j])&np.isfinite(yb[:,j]);u,v=ya[ok,j],yb[ok,j]
                    rho=float(spearmanr(u,v).statistic) if len(u)>=3 and np.ptp(u)>0 and np.ptp(v)>0 else np.nan
                    rows.append(dict(patient=s.patient,slide=s.name,scale=sz,endpoint=e,repeat=r,n=int(ok.sum()),rho=rho))
    result=pd.DataFrame(rows); log(f'[repeatability] records={len(result)}, finite_rho={result.rho.notna().sum()}, repeats={repeats}')
    return result
