"""Reproduce the frozen export audits; do not retrain or modify evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


class Closeout:
    def __init__(self, output):
        self.output = Path(output).resolve()
        self.inputs = ROOT / 'evidence' / 'inputs'

    def verify(self):
        for line in (ROOT / 'evidence' / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split('  ', 1)
            with (ROOT / name).open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != digest:
                raise ValueError(f'Checksum mismatch: {name}')
        print('[verify] frozen source and evidence checksums passed', flush=True)

    @staticmethod
    def execute(directory, args):
        print(f'[execute] {directory.name}: {args[0]}', flush=True)
        subprocess.run([sys.executable, *map(str, args)], cwd=directory, check=True)

    @staticmethod
    def compare(generated, reference):
        a, b = pd.read_csv(generated), pd.read_csv(reference)
        if a.shape != b.shape or not a.columns.equals(b.columns):
            raise ValueError(f'Table shape or schema changed: {generated}')
        error = 0.
        for name in a.columns:
            if pd.api.types.is_numeric_dtype(a[name]) and pd.api.types.is_numeric_dtype(b[name]):
                np.testing.assert_allclose(a[name], b[name], rtol=1e-11, atol=1e-12, equal_nan=True)
                delta = (a[name] - b[name]).abs().max()
                if pd.notna(delta):
                    error = max(error, float(delta))
            elif not a[name].equals(b[name]):
                raise ValueError(f'Table labels changed: {generated}/{name}')
        print(f'[compare] {generated.name}: rows={len(a)}, max_abs_error={error:.3g}', flush=True)
        return {'rows': len(a), 'max_abs_error': error}

    def reproduce(self):
        self.verify()
        self.output.mkdir(parents=True, exist_ok=False)
        flow = ROOT / 'source' / 'marrowflow_result_audit'
        field = ROOT / 'source' / 'marrowfield_review'
        previous = self.inputs / 'logs_results_marrow_.zip'
        current = self.inputs / 'logs_results_marrowfield.zip'
        results = {}
        for label, directory, inputs in [('flow', flow, [previous]), ('field', field, [current, previous])]:
            self.execute(directory, ['-m', 'unittest', 'discover', '-s', 'tests', '-v'])
            dest = self.output / label
            self.execute(directory, ['audit.py', *inputs, dest])
            reference = directory / 'results' if label == 'flow' else ROOT / 'evidence' / 'server_review'
            results[label] = {file.name: self.compare(dest / file.name, file) for file in sorted(reference.glob('*.csv'))}
        (self.output / 'verification.json').write_text(json.dumps(results, indent=2) + '\n')
        print('[complete] both export audits reproduced; no training performed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'reproduce'])
    parser.add_argument('--out', default='runs/closeout')
    args = parser.parse_args()
    study = Closeout(args.out)
    if args.command == 'verify':
        study.verify()
    else:
        study.reproduce()


if __name__ == '__main__':
    main()
