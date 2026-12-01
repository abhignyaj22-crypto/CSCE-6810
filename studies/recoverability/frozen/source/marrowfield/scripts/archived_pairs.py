import argparse,zipfile,io,sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from marrowfield.study import pair_metrics

def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('out');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(a.archive) as z:
        names=[n for n in z.namelist() if n.endswith('human_exploratory/predictions.csv.gz') and not n.startswith('__MACOSX')]
        if len(names)!=1:raise ValueError('Expected one human prediction table')
        d=pd.read_csv(io.BytesIO(z.read(names[0])),compression='gzip')
    d=d[d.scale==128]; keys=['patient','slide','endpoint','variant'];rows=[]
    for key,g in d.groupby(keys):
        if g.duplicated(['x','y']).any():raise ValueError('Duplicate grid key')
        for m in pair_metrics(g[['x','y']].to_numpy(),g.actual.to_numpy(),g.predicted.to_numpy(),[1,2,4,8]):rows.append(dict(zip(keys,key),**m))
    d=pd.DataFrame(rows);d.to_csv(out/'specimen_pairs.csv',index=False)
    metrics=['difference_mae','concordance']; k=['endpoint','variant','distance_tiles'];summary=d.groupby(k+['patient'])[metrics].mean().groupby(k)[metrics].mean();summary.to_csv(out/'summary.csv');print(f'[archived] groups={len(d)}, endpoints={d.endpoint.nunique()}, variants={d.variant.nunique()}')
if __name__=='__main__':main()
