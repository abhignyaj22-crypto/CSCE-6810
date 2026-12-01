import argparse,json
from pathlib import Path
import yaml
import numpy as np
from sklearn.model_selection import GroupKFold
from marrowfield.features import HumanSource,SyntheticFieldSource
from marrowfield.audit import verify_frozen_counts
from marrowfield.study import Study
from marrowfield.ingestion import digest,log


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--manifest');p.add_argument('--frozen-counts');p.add_argument('--folds');a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    log(f'[start] synthetic={cfg["synthetic"]} config_sha256={digest(a.config)}')
    if cfg['synthetic']:
        if a.manifest or a.frozen_counts or a.folds:raise ValueError('Synthetic mode cannot use human inputs')
        slides=list(SyntheticFieldSource(cfg['data'],cfg['seed']).load())
    else:
        if not all([a.manifest,a.frozen_counts,a.folds]):raise ValueError('Human mode requires manifest, frozen counts and original folds')
        expected=json.loads(Path('resources/reference_hashes.json').read_text())
        for key,path in [('manifest',a.manifest),('frozen_counts',a.frozen_counts),('folds',a.folds),('panel',cfg['data']['panel'])]:
            if digest(path)!=expected[key]:raise ValueError(f'Original {key} hash differs; matched run blocked')
        slides=list(HumanSource(cfg['data']).load(a.manifest));verify_frozen_counts(slides,a.frozen_counts,cfg['data']['endpoints'])
    groups=np.array(sorted({s.patient for s in slides}));universe=set(groups)
    if a.folds:folds=json.loads(Path(a.folds).read_text())
    else:folds=[dict(fold=i,train=groups[tr].tolist(),test=groups[te].tolist()) for i,(tr,te) in enumerate(GroupKFold(n_splits=3).split(groups,groups,groups))]
    seen=[]
    for f in folds:
        tr,te=set(f['train']),set(f['test'])
        if tr&te or tr|te!=universe or len(tr)<3 or not te:raise ValueError('Invalid grouped folds')
        seen.extend(f['test'])
    if sorted(seen)!=sorted(groups.tolist()):raise ValueError('Every group must be held out exactly once')
    (out/'folds.json').write_text(json.dumps(folds,indent=2));Study(cfg,out).run(slides,folds)
    (out/'receipt.json').write_text(json.dumps(dict(status='completed',config=cfg,groups=len(groups),input_sha256={k:digest(v) for k,v in vars(a).items() if k in ['manifest','frozen_counts','folds','config'] and v}),indent=2))

if __name__=='__main__':main()
