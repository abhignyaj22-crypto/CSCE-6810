"""Evaluate frozen out-of-fold image ordering without cross-fold stacking."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from .ordinal import OrdinalTransport


def log(message):
    print(message, flush=True)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def member(archive, suffix):
    names = [name for name in archive.namelist() if not name.startswith('__MACOSX/') and name.endswith(suffix) and '/human_' in name]
    if len(names)!=1:
        raise ValueError(f'Expected one {suffix}, found {names}')
    return names[0]


class FrozenPredictions:
    keys = ['patient','slide','fold','endpoint','x','y']

    def __init__(self, path, family):
        with ZipFile(path) as archive:
            self.folds = json.loads(archive.read(member(archive,'/folds.json')))
            data = pd.read_csv(archive.open(member(archive,'/predictions.csv.gz')),compression='gzip')
        self.family = family
        if family=='field':
            data = data.rename(columns={'view':'model','relative':'score'})
            data['scale']=128
        else:
            data = data.rename(columns={'variant':'model','predicted':'score'})
        self.data = data
        if data.duplicated(self.keys+['scale','model']).any():
            raise ValueError('Duplicate prediction keys')
        groups=set(data.patient); seen=[]
        for fold in self.folds:
            tr,te=set(fold['train']),set(fold['test'])
            if tr&te or tr|te!=groups or set(data.loc[data.fold==fold['fold'],'patient'])!=te:
                raise ValueError('Invalid fold isolation')
            seen.extend(te)
        if sorted(seen)!=sorted(groups):
            raise ValueError('Held-out groups not unique')
        log(f'[load] {family} rows={len(data):,} patients={len(groups)} folds={len(self.folds)} sha256={digest(path)}')

    def aligned(self, scale, models):
        data=self.data[self.data.scale==scale]
        anchor='constant' if self.family=='field' else 'median'
        base=data[data.model==anchor].set_index(self.keys).actual.sort_index()
        if base.empty:
            raise ValueError(f'No baseline {anchor} at {scale}')
        result=base.to_frame('actual')
        for model in models:
            block=data[data.model==model].set_index(self.keys).sort_index()
            if not block.index.equals(base.index):
                raise ValueError(f'Support mismatch {model}')
            np.testing.assert_allclose(block.actual,base,rtol=0,atol=1e-10,equal_nan=True)
            if not np.isfinite(block.score).all():
                raise ValueError(f'Nonfinite score {model}')
            result[model]=block.score
        return result.reset_index()


def differences(frame, step, models):
    # Pair each point with its positive x and y offsets exactly once.
    lookup={(x,y):i for i,(x,y) in enumerate(zip(frame.x,frame.y))}
    pairs=[(i,lookup[(x+dx,y+dy)]) for (x,y),i in lookup.items() for dx,dy in ((step,0),(0,step)) if (x+dx,y+dy) in lookup]
    if not pairs:
        return pd.DataFrame(columns=['actual',*models])
    a,b=np.asarray(pairs).T
    values=frame[['actual',*models]].to_numpy(float)
    delta=values[a]-values[b]
    return pd.DataFrame(delta[np.isfinite(delta[:,0])],columns=['actual',*models])


class Study:
    def __init__(self, config, root):
        self.config=config; self.root=Path(root)

    def run(self,out):
        out=Path(out);out.mkdir(parents=True,exist_ok=False)
        rows=[];receipts={}; matched=None; original_folds=None
        for family, settings in self.config['sources'].items():
            path=self.root/settings['archive']
            if digest(path)!=settings['sha256']:
                raise ValueError(f'Archive hash mismatch {family}')
            frozen=FrozenPredictions(path,family)
            receipts[family]=digest(path)
            if original_folds is None:
                original_folds=frozen.folds
            elif original_folds!=frozen.folds:
                raise ValueError('Frozen fold assignments differ')
            for scale_text,models in settings['scales'].items():
                scale=int(scale_text); data=frozen.aligned(scale,models)
                if scale==128:
                    anchor=data.set_index(FrozenPredictions.keys).actual.sort_index()
                    if matched is None:
                        matched=anchor
                    else:
                        if not anchor.index.equals(matched.index):raise ValueError('Cross-family support differs')
                        np.testing.assert_allclose(anchor,matched,rtol=0,atol=1e-10,equal_nan=True)
                        log(f'[match] 128 um cross-family target records={len(anchor):,}')
                for endpoint,ep in data.groupby('endpoint'):
                    for distance in self.config['distances_um']:
                        if distance%scale:continue
                        step=distance//scale
                        blocks={}
                        for (patient,slide),frame in ep.groupby(['patient','slide']):
                            pair=differences(frame,step,models)
                            blocks.setdefault(patient,[]).append(pair)
                        blocks={p:pd.concat(parts,ignore_index=True) for p,parts in blocks.items()}
                        for fold in frozen.folds:
                            # Only observed training targets enter the reference law.
                            # In particular, never fit a calibrator to other folds' scores.
                            training=[blocks[p].actual.to_numpy() for p in fold['train']]
                            law=OrdinalTransport().fit(training)
                            for patient in fold['test']:
                                test=blocks[patient];y=test.actual.to_numpy()
                                if not len(y):continue
                                base=law.evaluate(y,np.zeros(len(y)),0.)
                                ref=dict(crps=law.oriented.crps(y).mean(),mae=np.abs(y-law.oriented.median()).mean())
                                common=dict(family=family,scale=scale,endpoint=endpoint,distance_um=distance,fold=fold['fold'],patient=patient,pairs=len(y),train_pairs=sum(map(len,training)))
                                for model in models:
                                    score=test[model].to_numpy()
                                    for strength in self.config['strengths']:
                                        metrics=law.evaluate(y,score,strength)
                                        rows.append(dict(**common,model=model,strength=strength,**metrics,baseline_crps=base['crps'],baseline_mae=base['mae'],oriented_crps=ref['crps'],oriented_mae=ref['mae'],zero_mae=np.abs(y).mean(),point_mae=np.abs(y-score).mean(),crps_gain=base['crps']-metrics['crps'],oriented_gain=ref['crps']-metrics['crps'],mae_gain=np.abs(y).mean()-metrics['mae']))
                        log(f'[pairs] {family} scale={scale} {endpoint} distance={distance} patients={len(blocks)} pairs={sum(map(len,blocks.values())):,}')
        table=pd.DataFrame(rows)
        keys=['family','scale','endpoint','distance_um','model','strength']
        metrics=['crps','mae','coverage','width','brier','baseline_crps','baseline_mae','oriented_crps','oriented_mae','zero_mae','point_mae','crps_gain','oriented_gain','mae_gain']
        summary=table.groupby(keys)[metrics].mean().reset_index()
        count=table.groupby(keys).crps_gain.agg(patients='size',patients_improved=lambda x:int((x>0).sum())).reset_index()
        summary=summary.merge(count,on=keys,validate='one_to_one')
        primary=table[(table.family=='field')&(table.scale==128)&(table.endpoint=='MZB1')&(table.distance_um==128)&(table.strength==self.config['primary_strength'])].pivot(index='patient',columns='model',values=['crps','baseline_crps'])
        gains={'empirical':primary['baseline_crps']['native_local']-primary['crps']['native_local'],'geometry':primary['crps']['geometry']-primary['crps']['native_local']}
        rng=np.random.default_rng(7);diagnostics={}
        for name,values in gains.items():
            samples=rng.choice(values.to_numpy(),(10000,len(values)),replace=True).mean(1)
            diagnostics[name]={'mean':float(values.mean()),'patients_improved':int((values>0).sum()),'descriptive_bootstrap_95':np.quantile(samples,[.025,.975]).tolist()}
        (out/'primary_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
        table.to_csv(out/'patient_metrics.csv',index=False)
        summary.to_csv(out/'summary.csv',index=False)
        (out/'receipt.json').write_text(json.dumps(dict(inputs=receipts,config=self.config,rows=len(table),summary_rows=len(summary),scope='Retrospective, post-hoc method; no independent validation or new image training'),indent=2)+'\n')
        log(f'[complete] patient_metrics={len(table):,} summary={len(summary):,}')
