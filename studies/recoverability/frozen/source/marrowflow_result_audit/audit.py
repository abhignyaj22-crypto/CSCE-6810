"""Recompute exported OOF metrics and compare to a fold-training empirical law."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

KEY = ['patient', 'slide', 'scale', 'x', 'y', 'endpoint']
GROUP = ['patient', 'variant', 'scale', 'endpoint']
METRICS = ['mae', 'centered_mae', 'rho', 'crps', 'coverage', 'width']


def log(message):
    print(message, flush=True)


def rank(a, b):
    return spearmanr(a, b).statistic if len(a) >= 3 and np.ptp(a) and np.ptp(b) else np.nan


class EmpiricalLaw:
    """Equal patient weights; exact weighted empirical CRPS."""
    def __init__(self, frame):
        y = frame.actual.to_numpy()
        w = 1 / frame.groupby('patient').actual.transform('size').to_numpy()
        order = np.argsort(y, kind='stable')
        self.y, self.w = y[order], w[order] / w.sum()
        self.cw = np.r_[0., np.cumsum(self.w)]
        self.cy = np.r_[0., np.cumsum(self.y * self.w)]
        self.half_pair = np.sum(self.w * (self.y * self.cw[:-1] - self.cy[:-1]))

    def quantile(self, p):
        return self.y[min(np.searchsorted(self.cw[1:], p), len(self.y)-1)]

    def crps(self, a):
        j = np.searchsorted(self.y, a, side='right')
        absolute = a * self.cw[j] - self.cy[j] + self.cy[-1] - self.cy[j] - a * (self.cw[-1] - self.cw[j])
        return np.maximum(0, absolute - self.half_pair)


class Audit:
    def __init__(self, archive, output):
        self.archive, self.output = Path(archive), Path(output)
        self.output.mkdir(parents=True, exist_ok=False)

    def load(self):
        with ZipFile(self.archive) as z:
            prefix, = [n.removesuffix('receipt.json') for n in z.namelist() if n.endswith('runs/human_exploratory/receipt.json') and not n.startswith('__MACOSX')]
            self.receipt = json.loads(z.read(prefix + 'receipt.json'))
            self.folds = json.loads(z.read(prefix + 'folds.json'))
            self.report = pd.read_csv(z.open(prefix + 'patient_metrics.csv'))
            self.report_summary = pd.read_csv(z.open(prefix + 'summary.csv'))
            self.gains = pd.read_csv(z.open(prefix + 'paired_gains.csv'))
            self.repeat = pd.read_csv(z.open(prefix + 'split_repeatability.csv'))
            f = pd.read_csv(z.open(prefix + 'predictions.csv.gz'), compression='gzip')
        log(f'[load] rows={len(f)}, columns={len(f.columns)}, patients={f.patient.nunique()}, folds={f.fold.nunique()}')
        if self.receipt['status'] != 'completed' or f.duplicated(KEY+['variant']).any():
            raise ValueError('Run incomplete or duplicate prediction keys')
        if not np.isfinite(f[['predicted','lower','upper']]).all().all() or (f.lower>f.upper).any():
            raise ValueError('Invalid prediction intervals')
        if f.groupby(KEY).actual.nunique(dropna=False).max() != 1:
            raise ValueError('Target mismatch across variants')
        for scale, a in f.groupby('scale'):
            support = a[a.variant=='median'][KEY].set_index(KEY).index
            for variant, b in a.groupby('variant'):
                idx = b.set_index(KEY).index
                if len(idx)!=len(support) or len(idx.difference(support)):
                    raise ValueError(f'Support mismatch {scale}/{variant}')
        assignments = {}
        for fold in self.folds:
            tr, te = set(fold['train']), set(fold['test'])
            if tr & te or tr | te != set(f.patient):
                raise ValueError('Fold overlap or incomplete group coverage')
            for p in te:
                if p in assignments: raise ValueError('Repeated held-out group')
                assignments[p] = fold['fold']
        if set(assignments) != set(f.patient) or not f.patient.map(assignments).eq(f.fold).all():
            raise ValueError('Export contradicts held-out groups')
        log('[integrity] common support, targets, unique keys and held-out assignments verified')
        return f

    def metrics(self, f):
        rows=[]
        for key, a in f.dropna(subset=['actual']).groupby(GROUP):
            y, p = a.actual.to_numpy(), a.predicted.to_numpy()
            ym, pm = np.median(y), np.median(p)
            sy, sp = np.std(y), np.std(p)
            probabilistic = a.samples.iloc[0]>1
            rows.append(dict(zip(GROUP,key)) | dict(n=len(a),mae=np.abs(y-p).mean(),centered_mae=np.abs((y-ym)-(p-pm)).mean(),rho=rank(y,p),crps=a.crps.mean(),coverage=((y>=a.lower)&(y<=a.upper)).mean() if probabilistic else np.nan,width=(a.upper-a.lower).mean() if probabilistic else np.nan,actual_median=ym,predicted_median=pm,median_offset=abs(ym-pm),actual_sd=sy,predicted_sd=sp,sd_ratio=sp/sy if sy else np.nan,interval_score=((a.upper-a.lower)+20*np.maximum(a.lower-y,0)+20*np.maximum(y-a.upper,0)).mean() if probabilistic else np.nan))
        return pd.DataFrame(rows)

    def empirical(self, f):
        # Actual labels are unique across variants; only training groups supply reference laws.
        base=f[(f.variant=='median') & f.actual.notna()].copy()
        parts=[]
        for fold in self.folds:
            tr=base[base.patient.isin(fold['train'])]; te=base[base.patient.isin(fold['test'])]
            for (scale,e), a in te.groupby(['scale','endpoint']):
                train=tr[(tr.scale==scale)&(tr.endpoint==e)]
                law=EmpiricalLaw(train)
                b=a.copy(); b['variant']='empirical_train'; b['predicted']=law.quantile(.5); b['lower']=law.quantile(.05); b['upper']=law.quantile(.95); b['crps']=law.crps(b.actual.to_numpy()); b['samples']=2
                parts.append(b)
        return pd.concat(parts,ignore_index=True)

    def run(self):
        f=self.load(); m=self.metrics(f)
        # CRPS itself is only read from the export: original predictive draws are absent.
        merged=m.merge(self.report,on=GROUP,suffixes=('_new','_old'),validate='one_to_one')
        if len(merged)!=len(m) or len(m)!=len(self.report): raise ValueError('Metric group mismatch')
        differences={k:float(np.nanmax(np.abs(merged[k+'_new']-merged[k+'_old']))) for k in METRICS}
        for k in METRICS:
            if not np.allclose(merged[k+'_new'],merged[k+'_old'],atol=1e-6,rtol=1e-6,equal_nan=True): raise ValueError(f'Metric mismatch: {k}')
        log(f'[metrics] {len(m)} groups reproduced, max differences={differences}')
        emp=self.empirical(f); em=self.metrics(emp); allm=pd.concat([m,em],ignore_index=True)
        allm.to_csv(self.output/'patient_diagnostics.csv',index=False)
        summary=allm.groupby(['scale','endpoint','variant'],as_index=False)[METRICS+['median_offset','sd_ratio','interval_score']].mean()
        summary.to_csv(self.output/'summary.csv',index=False)
        contrasts=[]
        for (scale,e),a in allm.groupby(['scale','endpoint']):
            pivot=a.pivot(index='patient',columns='variant',values='crps')
            for variant in ['joint_flow','joint_cfm','joint_gaussian','joint_flow_noalign']:
                d=pivot.empirical_train-pivot[variant]
                contrasts.append(dict(scale=scale,endpoint=e,variant=variant,mean_crps_gain=d.mean(),positive=int((d>0).sum()),n=d.count()))
        pd.DataFrame(contrasts).to_csv(self.output/'empirical_crps_contrasts.csv',index=False)
        fine=f[(f.variant=='median')&(f.scale==128)].drop_duplicates(['slide','x','y']).copy()
        fine['px']=fine.x//2; fine['py']=fine.y//2
        children=fine.groupby(['slide','px','py']).size().value_counts().sort_index().to_dict()
        rel=self.repeat.groupby(['scale','endpoint','patient']).rho.median().groupby(['scale','endpoint']).median().reset_index(name='median_split_rho')
        rel.to_csv(self.output/'repeatability.csv',index=False)
        median=self.gains[self.gains.reference=='median']
        result=dict(archive_sha256=hashlib.file_digest(self.archive.open('rb'),'sha256').hexdigest(),records=len(f),measured=int(f.actual.notna().sum()),groups=len(m),maximum_metric_differences=differences,coarse_children={str(k):int(v) for k,v in children.items()},median_contrasts=len(median),positive_interval_over_median=int((median.conditional_bootstrap_low>0).sum()),limits='CRPS for trained models is exported, not independently reconstructed without draws; no raw image or count verification; all comparisons exploratory.')
        (self.output/'audit.json').write_text(json.dumps(result,indent=2))
        log(f'[complete] {result}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('archive'); parser.add_argument('output'); args=parser.parse_args(); Audit(args.archive,args.output).run()
