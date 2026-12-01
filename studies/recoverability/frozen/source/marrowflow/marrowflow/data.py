from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import zoom


def log(message):
    print(message, flush=True)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


@dataclass
class Slide:
    patient: str
    name: str
    grid: np.ndarray
    patches: np.ndarray
    counts: np.ndarray

    def validate(self, endpoints):
        n = len(self.grid)
        if not n or self.grid.shape != (n, 2) or len(np.unique(self.grid, axis=0)) != n:
            raise ValueError('Invalid grid')
        if self.patches.ndim != 5 or self.patches.shape[:3] != (n, 4, 1):
            raise ValueError('Expected [region, quadrant, channel, height, width]')
        if self.counts.shape != (n, endpoints + 1) or (self.counts < 0).any() or not np.equal(self.counts, np.floor(self.counts)).all():
            raise ValueError('Expected integer counts including disjoint other category')
        if not np.isfinite(self.patches).all() or not np.isfinite(self.counts).all():
            raise ValueError('Nonfinite input')
        log(f'[slide] {self.name}: grid={self.grid.shape}, patches={self.patches.shape}, counts={self.counts.shape}, measured={(self.counts.sum(1)>0).sum()}, transcripts={self.counts.sum()}')
        return self


class ImageGrid:
    def __init__(self, cfg):
        self.cfg = cfg

    def tiles(self, image, pixel):
        if image.ndim != 2 or not np.isfinite(pixel) or pixel <= 0:
            raise ValueError('Expected 2D DAPI and positive pixel scale')
        scale = self.cfg['scale_um']; side = self.cfg['patch_size']
        stride = max(1, int(np.sqrt(image.size / 200000)))
        lo, hi = np.quantile(np.asarray(image[::stride, ::stride], float), [.01, .995])
        if not np.isfinite([lo, hi]).all() or hi <= lo:
            raise ValueError('Degenerate DAPI')
        nx, ny = np.floor(np.array(image.shape[::-1]) * pixel / scale).astype(int)
        grids, patches = [], []
        for y in range(ny):
            for x in range(nx):
                x0, x1 = np.round(np.array([x, x + 1]) * scale / pixel).astype(int)
                y0, y1 = np.round(np.array([y, y + 1]) * scale / pixel).astype(int)
                tile = np.clip((image[y0:y1, x0:x1].astype(np.float32) - lo) / (hi - lo), 0, 1)
                if not np.isfinite(tile).all() or min(tile.shape) < 8:
                    raise ValueError('Invalid tile')
                if (tile > self.cfg['signal_threshold']).mean() < self.cfg['min_signal_fraction']:
                    continue
                half = zoom(tile, (2 * side / tile.shape[0], 2 * side / tile.shape[1]), order=1)
                if half.shape != (2 * side, 2 * side):
                    raise ValueError('Unexpected resampling shape')
                patches.append([half[a:a+side, b:b+side] for a in (0, side) for b in (0, side)])
                grids.append((x, y))
        log(f'[tiles] image={image.shape}, full={nx*ny}, eligible={len(grids)}, norm=({lo:.4g},{hi:.4g})')
        if not grids:
            raise ValueError('No image-eligible support')
        return np.asarray(grids), np.asarray(patches, np.float32)[:, :, None]

class XeniumSource:
    def __init__(self, cfg):
        self.cfg = cfg
        self.grid = ImageGrid(cfg)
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

    def read(self, row, base):
        paths = {k: base / row[k] for k in ('image', 'matrix', 'cells')}
        for key, path in paths.items():
            actual = digest(path)
            if row.get('sha256', {}).get(key) != actual:
                raise ValueError(f'{key} checksum missing or mismatched: {path}')
            log(f'[input] {row["slide"]} {key} bytes={path.stat().st_size} sha256={actual}')
        image = np.load(paths['image'], mmap_mode='r', allow_pickle=False)
        pixel = float(row['pixel_um'])
        origin = np.asarray(row['origin_um'], float)
        grid, patches = self.grid.tiles(image, pixel)
        counts = self.pool(paths['matrix'], paths['cells'], grid, origin)
        return Slide(str(row['patient']), str(row['slide']), grid, patches, counts).validate(len(self.endpoints))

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


class SyntheticSource:
    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, seed

    def load(self, manifest=None):
        rng = np.random.default_rng(self.seed)
        side = self.cfg['patch_size']; k = len(self.cfg['endpoints']); size = self.cfg.get('synthetic_grid', 8)
        grid = np.array([(x, y) for y in range(size) for x in range(size)])
        n = len(grid); xx, yy = np.meshgrid(np.linspace(-1, 1, side), np.linspace(-1, 1, side))
        for i in range(self.cfg.get('synthetic_patients', 8)):
            field = np.sin(grid[:, 0] / 2 + rng.uniform(-2, 2)) + np.cos(grid[:, 1] / 2 + rng.uniform(-2, 2))
            field += rng.normal(0, .2, n)
            radius = .22 + .20 / (1 + np.exp(-field))
            patches = np.stack([np.exp(-(xx**2+yy**2)/r**2) for r in radius])[:, None, None]
            patches = np.clip(np.repeat(patches, 4, axis=1) + rng.normal(0, .04, (n,4,1,side,side)),0,1).astype(np.float32)
            logits = np.column_stack([(-3 + (1 if j%2==0 else -1)*field*.7 + rng.normal(0,.18,n)) for j in range(k)] + [np.zeros(n)])
            p = np.exp(logits); p /= p.sum(1, keepdims=True)
            counts = np.stack([rng.multinomial(int(rng.integers(300,1000)), v) for v in p]); counts[0] = 0
            yield Slide(f'P{i:02}', f'S{i:02}', grid.copy(), patches, counts).validate(k)
