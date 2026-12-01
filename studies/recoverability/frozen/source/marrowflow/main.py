import argparse
from pathlib import Path
import json
import platform

import torch
import yaml

from marrowflow.data import SyntheticSource, XeniumSource, digest, log
from marrowflow.study import Study
from marrowflow.audit import verify_frozen_counts, split_repeatability


def main():
    parser=argparse.ArgumentParser(description='Multiscale marrow molecular recoverability')
    parser.add_argument('--frozen-counts'); parser.add_argument('--config',required=True); parser.add_argument('--manifest'); parser.add_argument('--out',required=True)
    args=parser.parse_args(); config=Path(args.config); cfg=yaml.safe_load(config.read_text()); torch.set_num_threads(cfg['threads'])
    if cfg['device']=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    if cfg['synthetic'] and args.manifest: raise ValueError('Synthetic run cannot accept human manifest')
    if not cfg['synthetic'] and not args.manifest: raise ValueError('Human manifest required')
    log(f'[start] synthetic={cfg["synthetic"]}, torch={torch.__version__}, device={cfg["device"]}, config_sha256={digest(config)}')
    src=SyntheticSource(cfg['data'],cfg['seed']) if cfg['synthetic'] else XeniumSource(cfg['data'])
    study=Study(cfg,args.out)
    receipt=dict(config=cfg,config_sha256=digest(config),python=platform.python_version(),torch=torch.__version__,manifest_sha256=digest(args.manifest) if args.manifest else None,panel_sha256=digest(cfg['data']['panel']) if not cfg['synthetic'] else None,status='started')
    path=study.out/'receipt.json'; path.write_text(json.dumps(receipt,indent=2))
    slides=list(src.load(args.manifest))
    if args.frozen_counts:
        if cfg['synthetic']: raise ValueError('Frozen human comparison cannot be synthetic')
        verify_frozen_counts(slides,args.frozen_counts,cfg['data']['endpoints'])
        receipt['frozen_counts_sha256']=digest(args.frozen_counts)
    split_repeatability(slides,cfg['data']['endpoints'],cfg['data']['scale_um'],cfg['seed']).to_csv(study.out/'split_repeatability.csv',index=False)
    study.run(slides)
    receipt['status']='completed'; path.write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()
