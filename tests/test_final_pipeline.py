import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import pandas as pd

from marrow_final.evidence import ProgramRegistry, LegacyAudit
from marrow_final.benchmark import CacheData, ProgramBenchmark, group_weights

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('assembly', ROOT/'scripts/assemble.py')
assembly = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assembly)


def fixture():
    rng = np.random.default_rng(7)
    n = 60
    groups = np.repeat([f'p{i}' for i in range(6)], 10)
    feature = rng.normal(size=(n,3,3))
    a = rng.poisson(np.exp(.4*feature[...,0]))
    shell = np.stack([a, a+1, a+2, a+3, a+4, np.full((n,3),100)],axis=-1)
    return CacheData(groups, groups, np.tile(np.arange(10),6), shell.cumsum(1), feature, feature[...,:1], rng.normal(size=(n,3,2)), rng.normal(size=(n,3,2)), fixture=True)


class TestEvidence(unittest.TestCase):
    def test_panel(self):
        table = ProgramRegistry(ROOT/'resources/programs.json', ROOT/'studies/recoverability/frozen/source/marrowflow/resources/shared336.json').audit()
        self.assertEqual(table.query('program=="wnt_core" and panel=="shared336"').available_n.item(), 0)
        self.assertEqual(table.query('program=="wnt_camdr" and panel=="development5001"').available_n.item(), 15)

    def test_historical_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            table = LegacyAudit(ROOT/'evidence/legacy_v3').run(Path(tmp))
            self.assertEqual(table.improved.tolist(), [3,21])
            self.assertAlmostEqual(table.median_paired_gain.iloc[1], .15741382539272306)

    def test_group_weights(self):
        groups = np.array(['a','a','b'])
        w = group_weights(groups)
        self.assertAlmostEqual(w[:2].sum(), w[2])

    def test_non_nested_rejected(self):
        f = fixture()
        f.counts[0,1,0] = 0
        with self.assertRaises(ValueError):
            f.__post_init__()

    def test_full_fixture(self):
        f = fixture()
        cfg = dict(outer_folds=3, inner_folds=2, seeds=[7], components=2, alphas=[10.,100.])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'run'
            table = ProgramBenchmark(cfg).run(f,out)
            self.assertEqual(len(table), 6*3*6*7)
            self.assertTrue(json.loads((out/'receipt.json').read_text())['fixture'])
            self.assertEqual(table.query('model=="constant"').pearson.notna().sum(),0)
            self.assertEqual(len(pd.read_csv(out/'paired_gains.csv')),6*3*6*4)

    def test_assembly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source, overlay, destination = tmp/'source', tmp/'overlay', tmp/'out'
            source.mkdir();overlay.mkdir()
            def run(*args):
                return subprocess.check_output(['git','-C',str(source),*args], text=True).strip()
            run('init','-b','main');run('config','user.email','test@example.invalid');run('config','user.name','Fixture')
            (source/'main.py').write_text('original\n');(source/'README.md').write_text('original\n')
            run('add','.');run('commit','-m','base');base=run('rev-parse','HEAD')
            run('switch','-c','research/geometric-field');(source/'model.py').write_text('model\n');run('add','.');run('commit','-m','model');head=run('rev-parse','HEAD')
            (overlay/'main.py').write_text('new\n');(overlay/'README.md').write_text('new\n');(overlay/'unique.txt').write_text('test\n')
            registry=dict(base='research/geometric-field',branches={'main':{'sha':base,'files':2},'research/geometric-field':{'sha':head,'files':3}})
            assembly.RepositoryAssembler(overlay,registry).install(destination,source)
            self.assertEqual((destination/'branch_main.py').read_text(),'original\n')
            self.assertEqual((destination/'main.py').read_text(),'new\n')
            self.assertEqual((destination/'model.py').read_text(),'model\n')
            self.assertEqual(assembly.git(destination,'rev-parse','refs/tags/frozen/main'),base)
            self.assertEqual(assembly.git(destination,'branch','--show-current'),'final/proposal-aligned')
            self.assertEqual(run('rev-parse','HEAD'),head)


if __name__ == '__main__':
    unittest.main()
