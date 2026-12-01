#!/usr/bin/env python3
"""Assemble one private repository from pinned Git history and the packaged studies."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def git(cwd, *args):
    return subprocess.check_output(['git', '-C', str(cwd), *args], text=True).strip()


def log(message):
    print(message, flush=True)


class RepositoryAssembler:
    def __init__(self, overlay, registry):
        self.overlay = Path(overlay).resolve()
        self.registry = registry

    def clone(self, target, source):
        log(f'[clone] source={source} target={target}')
        subprocess.run(['git', 'clone', '--no-checkout', '--no-hardlinks', str(source), str(target)], check=True)

    def audit(self, target):
        snapshots = {}
        for name, record in self.registry['branches'].items():
            sha = record['sha']
            try:
                if git(target, 'cat-file', '-t', sha) != 'commit':
                    raise ValueError(f'Not a commit: {name} {sha}')
            except subprocess.CalledProcessError:
                # A local clone may not yet contain all of the referenced research branches.
                subprocess.run(['git', '-C', str(target), 'fetch', 'origin', sha], check=True)
                if git(target, 'cat-file', '-t', sha) != 'commit':
                    raise ValueError(f'Not a commit: {sha}')
            tree = git(target, 'ls-tree', '-r', sha)
            files = {}
            for row in tree.splitlines():
                header, path = row.split('\t', 1)
                mode, kind, oid = header.split()
                if kind == 'blob':
                    files[path] = oid
            if len(files) != record['files']:
                raise ValueError(f'{name} expected {record["files"]} blobs; found {len(files)}')
            snapshots[name] = files
            git(target, 'update-ref', 'refs/tags/frozen/' + name, sha)
            log(f'[branch] {name} sha={sha} blobs={len(files)}')
        base = snapshots[self.registry['base']]
        rows = []
        for name, files in snapshots.items():
            missing = sorted(files.keys() - base.keys())
            changed = sorted(p for p in files.keys() & base.keys() if files[p] != base[p])
            allowed_changes = {'main.py', 'README.md', '.gitignore'}
            if set(changed) - allowed_changes or (name != 'main' and missing):
                raise ValueError(f'Unexpected divergent code: {name}, missing={missing}, changed={changed}')
            if name == 'main' and any(not (p.startswith('logs_results_marrow/') or p == 'phase10.log') for p in missing):
                raise ValueError('Unresolved main-only code or evidence')
            rows.append(dict(branch=name, blobs=len(files), missing_from_base=missing, differing_from_base=changed))
            log(f'[compare] {name} main_only_or_missing={len(missing)} differing={len(changed)}')
        return rows

    def install(self, target, source):
        target = Path(target).resolve()
        if target.exists():
            raise FileExistsError(f'Use a new destination: {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        # Build in a temporary sibling and move only after all checks succeed.
        with tempfile.TemporaryDirectory(prefix='.marrowp-', dir=target.parent) as tmp:
            work = Path(tmp) / 'repo'
            self.clone(work, source)
            rows = self.audit(work)
            base = self.registry['branches'][self.registry['base']]['sha']
            git(work, 'switch', '--detach', base)
            git(work, 'switch', '-c', 'final/proposal-aligned')
            (work/'branch_main.py').write_bytes((work/'main.py').read_bytes())
            copied = 0
            for item in sorted(self.overlay.rglob('*')):
                relative = item.relative_to(self.overlay)
                if not item.is_file() or any(p in ('.git', '__pycache__', '.venv') for p in relative.parts):
                    continue
                if relative.parts[0] == 'verification' and relative.name == 'assembly.json':
                    continue
                destination = work / relative
                if destination.exists() and relative.as_posix() not in ('main.py','README.md') and destination.read_bytes() != item.read_bytes():
                    raise ValueError(f'Unresolved overlay collision: {relative}')
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, destination)
                copied += 1
            with (work/'.gitignore').open('a') as stream:
                stream.write('\n# Private proposal and post-GitHub experiment artifacts\n/docs/SUBMITTED_PROPOSAL.docx\n/studies/recoverability/\n/evidence/legacy_v3/fixed_wnt_pearson.csv\n/verification/final/\n/runs/\n.venv/\n__pycache__/\n__MACOSX/\n')
            receipt = dict(base=base, archived_refs='refs/tags/frozen/*', branch='final/proposal-aligned', overlay_files=copied, comparisons=rows, status='local only; changes are not committed or published')
            (work/'verification').mkdir(exist_ok=True)
            (work/'verification/assembly.json').write_text(json.dumps(receipt, indent=2)+'\n')
            log(f'[assemble] base={base} preserved_branch_snapshots={len(rows)} overlay_files={copied}')
            # Original remote remains available for provenance, but no push is performed.
            work.rename(target)
        log(f'[complete] repository={target} remote_unchanged=true')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', help='Existing local clone (with all pinned refs), or omit for GitHub URL')
    parser.add_argument('--target', required=True, help='New destination directory')
    args = parser.parse_args()
    registry = json.loads((ROOT/'resources/branches.json').read_text())
    # Check supplied overlay hashes before copying. Standard library only.
    import hashlib
    for line in (ROOT/'FINAL_SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        with (ROOT/name).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'Overlay integrity mismatch: {name}')
    RepositoryAssembler(ROOT, registry).install(args.target, args.source or registry['remote'])


if __name__ == '__main__':
    main()
