"""Matched, patient-grouped benchmark for the amended full-panel count target."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .io import digest, log, write_json

PROGRAMS = ('wnt_camdr', 'wnt_core', 'adhesion_survival', 'pc_stress_survival', 't_exhaustion', 'cytotoxicity')
SCALES = (0, 30, 64)
VIEWS = ('constant', 'geometry', 'composition', 'morphology', 'control', 'combined', 'permuted_morphology')


def group_weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weight = 1. / counts[inverse]
    return weight / weight.mean()


def weighted_median(values, groups):
    w = group_weights(groups)
    out = []
    for target in values.T:
        order = np.argsort(target)
        idx = np.searchsorted(np.cumsum(w[order]), w.sum() / 2)
        out.append(target[order[min(idx, len(order) - 1)]])
    return np.asarray(out)


def correlation(x, y):
    x, y = x - x.mean(), y - y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / norm) if len(x) >= 3 and norm > 1e-12 else np.nan


@dataclass
class CacheData:
    group: np.ndarray
    slide: np.ndarray
    ids: np.ndarray
    counts: np.ndarray
    texture: np.ndarray
    embedding: np.ndarray
    geometry: np.ndarray
    composition: np.ndarray
    provisional: bool = False
    fixture: bool = False

    def __post_init__(self):
        n = len(self.group)
        if not n or len(self.slide) != n or len(self.ids) != n:
            raise ValueError('Incompatible group, slide or anchor arrays')
        if self.counts.shape != (n, 3, 6) or not np.isfinite(self.counts).all() or np.any(self.counts < 0) or not np.equal(self.counts, np.floor(self.counts)).all():
            raise ValueError('Expected integer atomic program counts and remainder')
        self.counts = self.counts.astype(np.int64)
        if np.any(np.diff(self.counts, axis=1) < 0) or np.any(self.counts.sum(-1) <= 0):
            raise ValueError('Non-nested counts or zero molecular denominator')
        for field in ('texture', 'embedding', 'geometry', 'composition'):
            arr = getattr(self, field)
            if arr.ndim != 3 or arr.shape[:2] != (n, 3) or not np.isfinite(arr).all():
                raise ValueError(f'Invalid {field} shape or values: {arr.shape}')
        keys = list(zip(self.slide, self.ids))
        if len(set(keys)) != n:
            raise ValueError('Duplicate slide/anchor IDs')
        for slide in np.unique(self.slide):
            if len(np.unique(self.group[self.slide == slide])) != 1:
                raise ValueError('One slide maps to multiple patient groups')
        if not self.fixture and (self.provisional or len(np.unique(self.group)) != 21 or len(np.unique(self.slide)) != 21):
            raise ValueError('Primary benchmark requires 21 reviewed groups and 21 original biopsies; no provisional mode')
        depth = self.counts.sum(-1)
        atoms = self.counts[..., :5]
        numerator = np.concatenate([atoms[..., :2].sum(-1, keepdims=True), atoms], axis=-1)
        self.y = np.log1p(10000. * numerator / depth[..., None])
        log(f'[cache] anchors={n:,} groups={len(np.unique(self.group))} slides={len(np.unique(self.slide))} counts={self.counts.shape} targets={self.y.shape} fixture={self.fixture}')
        log(f'[target] scale_depth_median={np.median(depth, axis=0).tolist()} nonzero_targets={(numerator>0).sum(axis=0).tolist()}')

    @classmethod
    def from_branch(cls, path):
        from marrow.multiscale.human import Cache
        cache = Cache(path)
        config = cache.audit['config']
        if config['support'] != 'original_qc' or config['fov_um'] != [27, 60, 128]:
            raise ValueError('Unexpected support or physical image fields')
        expected = {f'GSM{i}' for i in range(9035023, 9035044)}
        if set(cache.slide) != expected:
            raise ValueError('Cache differs from the original 21-biopsy cohort')
        original = Path(__file__).resolve().parents[1] / 'resources/programs.json'
        import json
        excluded = set().union(*map(set, json.loads(original.read_text())['original'].values()))
        if any(excluded.intersection(genes) for genes in cache.audit['marker_proxies'].values()):
            raise ValueError('Target genes in composition controls')
        # Cache validates individual artifact hashes and registry; provenance review remains external.
        data = cls(cache.group, cache.slide, cache.data['ids'], cache.data['counts'], cache.data['texture'], cache.data['embedding'], cache.data['geometry'], cache.data['composition'], cache.audit['provisional'])
        data.cache_sha256 = digest(Path(path)/'manifest.json')
        return data


class FoldFeatures:
    """One fold-local image transform reused by all matched information views."""
    def __init__(self, data, scale, train, test, components, seed):
        group = data.group[train]
        weight = group_weights(group)
        n = len(data.group)
        # The image pyramid uses the fields 27, 60 and 128 µm, matching the three target scales.
        texture = data.texture[:, :scale+1].reshape(n, -1)
        embeddings = data.embedding[:, :scale+1].reshape(n, -1)
        image_parts = [self.standardize(texture, train, weight)]
        if embeddings.shape[1]:
            embeddings = self.standardize(embeddings, train, weight)
            # The branch cache caps anchors per biopsy; PCA is unweighted, strictly training-only.
            dim = min(components, len(train)-1, embeddings.shape[1])
            pca = PCA(n_components=dim, svd_solver='randomized', random_state=seed)
            pca.fit(embeddings[train])
            image_parts.append(self.standardize(pca.transform(embeddings), train, weight))
        image = np.concatenate(image_parts, axis=1)
        geometry = self.standardize(data.geometry[:, scale], train, weight)
        composition = self.standardize(data.composition[:, scale], train, weight)
        control = np.concatenate([geometry, composition], axis=1)
        self.views = dict(geometry=geometry, composition=composition, morphology=image, control=control, combined=np.concatenate([control, image], axis=1), permuted_morphology=image)
        self.train, self.test = train, test
        log(f'[features] radius={SCALES[scale]} train={len(train):,} heldout={len(test):,} morphology_dim={image.shape[1]} control_dim={control.shape[1]}')

    @staticmethod
    def standardize(values, train, weight):
        return StandardScaler().fit(values[train], sample_weight=weight).transform(values).astype(np.float32)

    def fit_predict(self, name, target, group, alpha, seed):
        train, test = self.train, self.test
        y = target[train].copy()
        weight = group_weights(group[train])
        if name == 'constant':
            return np.broadcast_to(weighted_median(y, group[train]), (len(test), y.shape[1])).copy()
        if name == 'permuted_morphology':
            rng = np.random.default_rng(seed)
            for g in np.unique(group[train]):
                ids = np.flatnonzero(group[train] == g)
                y[ids] = y[rng.permutation(ids)]
        x = self.views[name]
        reg = Ridge(alpha=alpha).fit(x[train], y, sample_weight=weight)
        return np.clip(reg.predict(x[test]), 0, np.log1p(10000.))


class ProgramBenchmark:
    """Nested grouped point-model benchmark; never use outer outcomes for tuning."""
    def __init__(self, config):
        self.cfg = config
        if not config['alphas'] or any(a <= 0 for a in config['alphas']):
            raise ValueError('Ridge penalties must be positive')

    @staticmethod
    def splits(groups, count):
        if len(np.unique(groups)) < count or count < 2:
            raise ValueError('Insufficient independent groups')
        for train, test in GroupKFold(count).split(groups, groups=groups):
            if set(groups[train]) & set(groups[test]):
                raise ValueError('Group leakage')
            yield train, test

    def choose(self, data, scale, train, seed):
        scores = {(name, alpha): [] for name in VIEWS if name not in ('constant', 'permuted_morphology') for alpha in self.cfg['alphas']}
        for a, b in self.splits(data.group[train], self.cfg['inner_folds']):
            tr, va = train[a], train[b]
            features = FoldFeatures(data, scale, tr, va, self.cfg['components'], seed)
            for (name, alpha), values in scores.items():
                pred = features.fit_predict(name, data.y[:, scale], data.group, alpha, seed)
                errors = np.abs(pred[:, 0] - data.y[va, scale, 0])
                patient_errors = [errors[data.group[va] == g].mean() for g in np.unique(data.group[va])]
                values.extend(patient_errors)
                log(f'[inner] model={name} alpha={alpha:g} groups={len(patient_errors)} primary_mae={np.mean(patient_errors):.6f}')
        # Minimize primary union MAE on inner held-out specimens, break ties toward stronger shrinkage.
        choice = {name: min(self.cfg['alphas'], key=lambda a: (np.mean(scores[name, a]), -a)) for name in VIEWS if name not in ('constant', 'permuted_morphology')}
        choice['permuted_morphology'] = choice['morphology']
        choice['constant'] = None
        log(f'[select] radius={SCALES[scale]} seed={seed} penalties={choice}')
        return choice

    def metrics(self, data, test, predictions, scale, fold, seed, name, alpha):
        rows = []
        for patient in np.unique(data.group[test]):
            keep = data.group[test] == patient
            actual = data.y[test[keep], scale]
            pred = predictions[keep]
            for k, program in enumerate(PROGRAMS):
                a, b = actual[:, k], pred[:, k]
                rows.append(dict(seed=seed, fold=fold, group=str(patient), program=program, radius_um=SCALES[scale], model=name, alpha=alpha, n=len(a), pearson=correlation(a,b), spearman=correlation(rankdata(a),rankdata(b)), mae=float(np.abs(a-b).mean()), centered_mae=float(np.abs((a-np.mean(a))-(b-np.mean(b))).mean())))
        return rows

    def run(self, data, out):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        rows, folds, prediction_index = [], [], []
        (out / 'predictions').mkdir()
        for fold, (train, test) in enumerate(self.splits(data.group, self.cfg['outer_folds'])):
            folds.append(dict(fold=fold, train=sorted(set(data.group[train])), test=sorted(set(data.group[test]))))
            log(f'[fold] {fold} train_groups={len(set(data.group[train]))} test_groups={len(set(data.group[test]))} train_anchors={len(train):,} test_anchors={len(test):,}')
            for seed in self.cfg['seeds']:
                for scale in range(len(SCALES)):
                    choice = self.choose(data, scale, train, seed)
                    features = FoldFeatures(data, scale, train, test, self.cfg['components'], seed)
                    for name in VIEWS:
                        pred = features.fit_predict(name, data.y[:, scale], data.group, choice[name], seed)
                        results = self.metrics(data, test, pred, scale, fold, seed, name, choice[name])
                        rows.extend(results)
                        shard = out / 'predictions' / f'{fold}_{seed}_{SCALES[scale]}_{name}.npz'
                        np.savez_compressed(shard, group=data.group[test], slide=data.slide[test], ids=data.ids[test], actual=data.y[test,scale], predicted=pred)
                        prediction_index.append(dict(file=shard.relative_to(out).as_posix(), sha256=digest(shard), rows=len(test), fold=fold, seed=seed, radius_um=SCALES[scale], model=name))
                        log(f'[predict] fold={fold} seed={seed} radius={SCALES[scale]} model={name} output={pred.shape} primary_mae={np.abs(pred[:,0]-data.y[test,scale,0]).mean():.6f}')
        table = pd.DataFrame(rows)
        keys = ['seed', 'group', 'program', 'radius_um', 'model']
        if table.duplicated(keys).any():
            raise ValueError('Repeated held-out group')
        table.to_csv(out/'patient_metrics.csv', index=False)
        # The seed is a sensitivity analysis, not a replication unit.
        summary = table.groupby(['seed','program','radius_um','model'], as_index=False).agg(groups=('group','nunique'), valid_pearson=('pearson','count'), median_pearson=('pearson','median'), median_spearman=('spearman','median'), mean_mae=('mae','mean'), mean_centered_mae=('centered_mae','mean'))
        summary.to_csv(out/'summary.csv', index=False)
        pairs = []
        for candidate, reference in [('morphology','composition'), ('morphology','geometry'), ('combined','control'), ('morphology','permuted_morphology')]:
            join = ['seed','group','program','radius_um']
            a = table[table.model == candidate].set_index(join)
            b = table[table.model == reference].set_index(join)
            if not a.index.equals(b.index):
                raise ValueError('Unmatched support')
            p = pd.DataFrame(dict(pearson_gain=a.pearson-b.pearson, mae_gain=b.mae-a.mae)).reset_index()
            p['candidate'], p['reference'] = candidate, reference
            pairs.append(p)
        paired = pd.concat(pairs, ignore_index=True)
        paired.to_csv(out/'paired_gains.csv', index=False)
        comparisons = []
        rng = np.random.default_rng(7)
        for key, block in paired.groupby(['seed','program','radius_um','candidate','reference']):
            for metric, reducer in [('pearson_gain', np.median), ('mae_gain', np.mean)]:
                values = block[metric].dropna().to_numpy()
                if len(values):
                    draws = values[rng.integers(0, len(values), (self.cfg.get('bootstrap_repeats', 10000), len(values)))]
                    lo, hi = np.quantile(reducer(draws, axis=1), [.025,.975])
                    effect = reducer(values)
                else:
                    effect = lo = hi = np.nan
                comparisons.append(dict(zip(['seed','program','radius_um','candidate','reference'],key), metric=metric, valid_groups=len(values), effect=effect, improved=int((values>0).sum()), descriptive_low=lo, descriptive_high=hi))
        pd.DataFrame(comparisons).to_csv(out/'contrast_summary.csv', index=False)
        write_json(out/'prediction_index.json', prediction_index)
        write_json(out/'receipt.json', dict(config=self.cfg, folds=folds, records=len(table), cache_sha256=getattr(data,'cache_sha256',None), fixture=data.fixture, claim='Software fixture only' if data.fixture else 'Retrospective amended full-panel benchmark; not independent clinical validation'))
        log(f'[complete] metrics={len(table):,} summary={len(summary):,} contrasts={sum(map(len,pairs)):,}')
        return table
