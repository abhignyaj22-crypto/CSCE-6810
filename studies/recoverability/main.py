"""Unified research entry point; archived training and final analysis are isolated."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import yaml
from marrow.study import Study

ROOT = Path(__file__).resolve().parent


def execute(directory, args):
    print(f'[execute] {directory.name}: {args}', flush=True)
    subprocess.run([sys.executable, *map(str,args)],cwd=directory,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('verify')
    audit=sub.add_parser('reproduce'); audit.add_argument('--out',required=True)
    ordinal=sub.add_parser('ordinal'); ordinal.add_argument('--config',default=str(ROOT/'configs/ordinal.yaml')); ordinal.add_argument('--out',required=True)
    for name in ('flow','field'):
        train=sub.add_parser(name);train.add_argument('--config',required=True);train.add_argument('--out',required=True);train.add_argument('--manifest');train.add_argument('--frozen-counts');train.add_argument('--folds')
    args=parser.parse_args()
    if args.command=='verify':
        execute(ROOT/'frozen',['main.py','verify'])
        for settings in json.loads((ROOT/'configs/ordinal.yaml').read_text())['sources'].values():
            from marrow.study import digest
            if digest(ROOT/settings['archive'])!=settings['sha256']:raise ValueError('Archive changed')
    elif args.command=='reproduce':
        execute(ROOT/'frozen',['main.py','reproduce','--out',Path(args.out).resolve()])
    elif args.command=='ordinal':
        Study(yaml.safe_load(Path(args.config).read_text()),ROOT).run(Path(args.out).resolve())
    else:
        if args.command=='flow' and args.folds:
            parser.error('The frozen flow workflow creates its own grouped folds')
        directory=ROOT/'frozen/source'/('marrow'+args.command)
        config=Path(args.config);config=config.resolve() if config.exists() else directory/config
        cmd=['main.py','--config',config,'--out',Path(args.out).resolve()]
        for name in ('manifest','frozen_counts','folds'):
            value=getattr(args,name)
            if value:cmd.extend(['--'+name.replace('_','-'),Path(value).resolve()])
        execute(directory,cmd)


if __name__=='__main__':main()
