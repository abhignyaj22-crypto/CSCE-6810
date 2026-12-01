import argparse
from pathlib import Path
import sys

import yaml

from marrow_final.io import execute, verify_hashes
from marrow_final.evidence import EvidenceStudy

ROOT = Path(__file__).resolve().parent


def main():
    historical = {'program-screen', 'human-research', 'geometric', 'research-smoke', 'final-report', 'verify-evidence', 'matched-reliability'}
    if len(sys.argv) > 1 and (sys.argv[1] == 'branch' or sys.argv[1] in historical or (sys.argv[1].startswith('--') and sys.argv[1] != '--help')):
        target = ROOT / 'branch_main.py'
        if not target.exists():
            raise SystemExit('The pinned GitHub source is not assembled. Run scripts/assemble.py first.')
        execute(ROOT, [target, *(sys.argv[2:] if sys.argv[1] == 'branch' else sys.argv[1:])])
        return
    if len(sys.argv) > 1 and sys.argv[1] == 'marker':
        execute(ROOT / 'studies/recoverability', ['main.py', *sys.argv[2:]])
        return
    parser = argparse.ArgumentParser(description='MarrowP: final proposal-aligned evidence and optional raw-data research')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('verify')
    report = commands.add_parser('report')
    report.add_argument('--config', default=str(ROOT / 'configs/final.yaml'))
    report.add_argument('--out', required=True)
    report.add_argument('--summary-only', action='store_true')
    primary = commands.add_parser('program-benchmark')
    primary.add_argument('--cache', required=True)
    primary.add_argument('--config', default=str(ROOT / 'configs/program_benchmark.yaml'))
    primary.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        verify_hashes(ROOT, ROOT / 'FINAL_SHA256SUMS')
    elif args.command == 'report':
        verify_hashes(ROOT, ROOT / 'FINAL_SHA256SUMS')
        EvidenceStudy(ROOT, yaml.safe_load(Path(args.config).read_text())).run(args.out, not args.summary_only)
    else:
        from marrow_final.benchmark import ProgramBenchmark, CacheData
        ProgramBenchmark(yaml.safe_load(Path(args.config).read_text())).run(CacheData.from_branch(args.cache), args.out)


if __name__ == '__main__':
    main()
