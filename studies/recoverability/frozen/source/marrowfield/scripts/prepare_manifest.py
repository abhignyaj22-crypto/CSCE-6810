"""Add checksums without asserting biological or registration review."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');a=p.parse_args()
    source=Path(a.source).resolve();out=Path(a.output).resolve()
    if out.exists(): raise FileExistsError(out)
    rows=json.loads(source.read_text())
    for row in rows:
        if row.get('registration_reviewed') is not True or not row.get('coordinate_source') or not row.get('patient'):
            raise ValueError('Review registration, coordinate provenance and patient mapping before hashing; do not change flags just to run')
        row['sha256']={}
        for k in ['image','matrix','cells']:
            path=(source.parent/row[k]).resolve();row[k]=str(path)
            with path.open('rb') as f: row['sha256'][k]=hashlib.file_digest(f,'sha256').hexdigest()
            print(row['slide'],k,path.stat().st_size,row['sha256'][k],flush=True)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(rows,indent=2))

if __name__=='__main__': main()
