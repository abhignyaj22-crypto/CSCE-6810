from pathlib import Path
import json

import numpy as np
import pandas as pd

from .io import digest, execute, log, write_json


class ProgramRegistry:
    def __init__(self, source, shared_panel):
        registry = json.loads(Path(source).read_text())
        self.original = registry['original']
        self.missing = set(registry['absent_development5001'])
        self.shared = set(json.loads(Path(shared_panel).read_text()))
        if len(self.shared) != 336:
            raise ValueError('Expected 336 distinct shared genes')
        atomic = [g for key, genes in self.original.items() if key != 'wnt_camdr' for g in genes]
        if len(atomic) != len(set(atomic)):
            raise ValueError('Overlapping atomic programs')
        if set(self.original['wnt_camdr']) != set(self.original['wnt_core'] + self.original['adhesion_survival']):
            raise ValueError('Wnt union mismatch')

    def audit(self):
        rows = []
        for name, genes in self.original.items():
            for panel, measured in [('development5001', set(genes) - self.missing), ('shared336', self.shared)]:
                present = [g for g in genes if g in measured]
                rows.append(dict(program=name, panel=panel, original_n=len(genes), available_n=len(present), available=';'.join(present), missing=';'.join(g for g in genes if g not in measured)))
                log(f'[panel] {name} {panel} coverage={len(present)}/{len(genes)}')
        return pd.DataFrame(rows)


class LegacyAudit:
    def __init__(self, source, seed=7, repeats=10000):
        self.source = Path(source)
        self.seed = seed
        self.repeats = repeats

    def run(self, out):
        table = pd.read_csv(self.source / 'fixed_wnt_pearson.csv')
        if len(table) != 21 or table.patient.duplicated().any() or not np.isfinite(table.iloc[:, 1:]).all().all():
            raise ValueError('Expected complete 21-specimen matched Wnt extract')
        if (table.iloc[:, 1:].abs() > 1).any().any():
            raise ValueError('Correlation outside [-1,1]')
        summary = pd.read_csv(self.source / 'fixed_targets.csv')
        rows = []
        rng = np.random.default_rng(self.seed)
        indices = rng.integers(0, len(table), size=(self.repeats, len(table)))
        for scale, label in [('cell', 'cell'), ('neighborhood', '30um')]:
            image, control = table[f'{scale}_anchor_model'].to_numpy(), table[f'{scale}_composition'].to_numpy()
            gain = image - control
            bootstrap = np.median(gain[indices], axis=1)
            lo, hi = np.quantile(bootstrap, [.025, .975])
            row = dict(scale=label, specimens=len(gain), anchor_model_median_r=float(np.median(image)), composition_median_r=float(np.median(control)), median_paired_gain=float(np.median(gain)), mean_paired_gain=float(gain.mean()), improved=int((gain > 0).sum()), worse=int((gain < 0).sum()), descriptive_ci_low=float(lo), descriptive_ci_high=float(hi))
            target = summary.query('program == "wnt_camdr" and scale == @label').iloc[0]
            if abs(row['anchor_model_median_r'] - target.anchor_model_r) > .0005 or abs(row['composition_median_r'] - target.composition_r) > .0005:
                raise ValueError('Legacy median fails to reproduce rounded export')
            rows.append(row)
            table[f'{scale}_gain'] = gain
            log(f'[legacy] {label} n={len(gain)} anchor_r={np.median(image):.6f} control_r={np.median(control):.6f} paired_median={np.median(gain):.6f} improved={(gain>0).sum()}/{len(gain)}')
        table.to_csv(out / 'v3_paired_wnt.csv', index=False)
        result = pd.DataFrame(rows)
        result.to_csv(out / 'v3_paired_summary.csv', index=False)
        summary['difference_of_medians'] = summary.anchor_model_r - summary.composition_r
        summary.to_csv(out / 'v3_fixed_programs.csv', index=False)
        return result


class EvidenceStudy:
    def __init__(self, root, config):
        self.root = Path(root)
        self.cfg = config
        self.research = self.root / 'studies/recoverability'

    def run(self, out, reproduce=True):
        out = Path(out).resolve()
        out.mkdir(parents=True, exist_ok=False)
        log('[stage 1] biological registry and original proposal evidence')
        panel = ProgramRegistry(self.root / 'resources/programs.json', self.research / 'frozen/source/marrowflow/resources/shared336.json').audit()
        panel.to_csv(out / 'panel_coverage.csv', index=False)
        legacy = LegacyAudit(self.root / 'evidence/legacy_v3', self.cfg['seed'], self.cfg['bootstrap_repeats']).run(out)
        log('[stage 2] frozen regional studies')
        for name in ('endpoint_reliability.csv','transfer.csv'):
            ref = pd.read_csv(self.root/'evidence/phase10_reference'/name)
            ref.to_csv(out/f'phase10_{name}', index=False)
            log(f'[reference] {name} rows={len(ref)} source=GitHub_frozen_summary')
        execute(self.research, ['main.py', 'verify'])
        if reproduce:
            execute(self.research, ['main.py', 'reproduce', '--out', out / 'marker_audits'])
            execute(self.research, ['main.py', 'ordinal', '--out', out / 'ordinal'])
            for file in ('summary.csv', 'patient_metrics.csv', 'primary_diagnostics.json', 'receipt.json'):
                if digest(out / 'ordinal' / file) != digest(self.research / 'verification/ordinal' / file):
                    raise ValueError(f'Ordinal reproduction differs: {file}')
            ordinal_path = out / 'ordinal/summary.csv'
        else:
            ordinal_path = self.research / 'verification/ordinal/summary.csv'
        table = pd.read_csv(ordinal_path)
        primary = table.query('family=="field" and scale==128 and endpoint=="MZB1" and distance_um==128 and strength==0.2')
        native = primary.loc[primary.model == 'native_local'].iloc[0]
        geometry = primary.loc[primary.model == 'geometry'].iloc[0]
        marker = dict(model='SODT native local', n=int(native.patients), crps=float(native.crps), empirical_crps=float(native.baseline_crps), geometry_crps=float(geometry.crps), gain_empirical=float(native.baseline_crps-native.crps), gain_geometry=float(geometry.crps-native.crps), patients_improved=int(native.patients_improved))
        write_json(out / 'marker_primary.json', marker)
        gates = pd.DataFrame([
            ('Original cell-level Wnt hypothesis', 'NOT_ESTABLISHED', 'Fixed target image correlation below composition; no matched geometry-only result in V3.'),
            ('Amended 30 µm Wnt hypothesis', 'EXPLORATORY', 'Historical positive association; cohort-normalized targets, seven folds, incomplete matched controls; amended full-panel benchmark has no verified human execution in supplied evidence.'),
            ('Marker quantitative recoverability', 'NOT_ESTABLISHED', 'No primary absolute/difference superiority; four markers are not Wnt proxies.'),
            ('Ordinal marker distribution', 'EXPLORATORY', 'Retrospective CRPS improvement; reused development cohort.'),
            ('Clinical drug resistance', 'NOT_ESTABLISHED', 'No image-linked treatment outcomes or independent replication.')], columns=['claim','status','reason'])
        gates.to_csv(out / 'claim_ledger.csv', index=False)
        write_json(out / 'receipt.json', dict(legacy_rows=42, marker_comparisons=len(table), reproduced=reproduce, scope='Retrospective development-cohort evidence; no new human training; original primary hypothesis not established.'))
        log(f'[stage 3] report legacy={len(legacy)} panel={len(panel)} ordinal={len(table)} claims={len(gates)}')
