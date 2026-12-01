import hashlib
import json
from pathlib import Path
import subprocess
import sys


def log(message):
    print(message, flush=True)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verify_hashes(root, manifest):
    entries = Path(manifest).read_text().splitlines()
    for line in entries:
        expected, relative = line.split('  ', 1)
        path = root / relative
        if digest(path) != expected:
            raise ValueError(f'Checksum mismatch: {relative}')
    log(f'[integrity] verified={len(entries)} manifest={manifest}')
    return len(entries)


def execute(root, command):
    log(f'[dispatch] cwd={root} args={command}')
    subprocess.run([sys.executable, *map(str, command)], cwd=root, check=True)
