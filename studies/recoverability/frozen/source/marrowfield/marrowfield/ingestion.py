from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


def log(message):
    print(message, flush=True)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class XeniumSource:
    def __init__(self, cfg):
        self.cfg = cfg
        self.endpoints = cfg['endpoints']
        self.panel = json.loads(Path(cfg['panel']).read_text())
        if isinstance(self.panel, dict):
            raise ValueError('Panel must be a JSON list of exact gene names; see scripts/import_panel.py')
        if len(set(self.panel)) != len(self.panel) or len(set(self.endpoints)) != len(self.endpoints) or not set(self.endpoints) < set(self.panel):
            raise ValueError('Invalid frozen panel/endpoints')

    def load(self, manifest):
        manifest = Path(manifest)
        rows = json.loads(manifest.read_text())
        if len({r['slide'] for r in rows}) != len(rows):
            raise ValueError('Duplicate slide IDs')
        for row in rows:
            if row.get('registration_reviewed') is not True or not row.get('patient') or not row.get('coordinate_source'):
                raise ValueError('Human analysis requires reviewed registration and patient mapping')
            yield self.read(row, manifest.parent)

    def pool(self, matrix, cells, grid, origin):
        if origin.shape != (2,) or not np.isfinite(origin).all():
            raise ValueError('Invalid physical origin')
        with h5py.File(matrix, 'r') as f:
            m = f['matrix']; genes = m['features/name'].asstr()[:]; ids = m['barcodes'].asstr()[:]
            count = sparse.csc_matrix((m['data'][:], m['indices'][:], m['indptr'][:]), shape=tuple(m['shape'][:])).T.tocsr()
            if 'feature_type' in m['features']:
                keep = m['features/feature_type'].asstr()[:] == 'Gene Expression'
                count, genes = count[:, keep], genes[keep]
        if len(set(genes)) != len(genes) or len(set(ids)) != len(ids) or not np.isfinite(count.data).all() or (count.data < 0).any() or not np.equal(count.data, np.floor(count.data)).all():
            raise ValueError('Duplicate identifiers or invalid counts')
        count = count.astype(np.int64)
        cols = pd.Index(genes).get_indexer(self.panel)
        if (cols < 0).any():
            raise ValueError('Frozen panel absent; no silent intersection')
        table = pd.read_parquet(cells) if cells.suffix == '.parquet' else pd.read_csv(cells, dtype={'cell_id': str})
        if table.cell_id.isna().any() or table.cell_id.duplicated().any():
            raise ValueError('Invalid cell IDs')
        index = pd.Index(ids).get_indexer(table.cell_id.astype(str))
        xy = table[['x_centroid', 'y_centroid']].to_numpy(float)
        if (index < 0).any() or not np.isfinite(xy).all() or len(index) != len(ids):
            raise ValueError('Coordinate and count barcode sets must match exactly')
        count = count[index]
        coord = np.floor((xy - origin) / self.cfg['scale_um']).astype(int)
        lookup = {tuple(g): i for i, g in enumerate(grid)}
        assigned = np.array([lookup.get(tuple(g), -1) for g in coord]); ok = assigned >= 0
        membership = sparse.csr_matrix((np.ones(ok.sum(), dtype=np.int64), (assigned[ok], np.flatnonzero(ok))), shape=(len(grid), len(xy)))
        depth = np.asarray((membership @ count[:, cols]).sum(1)).ravel()
        selected = (membership @ count[:, pd.Index(genes).get_indexer(self.endpoints)]).toarray()
        log(f'[pool] raw={count.shape}, nnz={count.nnz}, assigned_cells={ok.sum()}/{len(ok)}, depth={depth.sum()}')
        return np.column_stack([selected, depth - selected.sum(1)])

