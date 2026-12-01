import json
import tempfile
from pathlib import Path
import unittest

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from marrowflow.data import XeniumSource,digest
from marrowflow.audit import verify_frozen_counts


class DataTests(unittest.TestCase):
    def test_fixture_and_frozen_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); panel=p/'panel.json';panel.write_text(json.dumps(['A','B','other']))
            cfg=dict(panel=str(panel),endpoints=['A','B'],scale_um=16,patch_size=8,signal_threshold=.1,min_signal_fraction=.05)
            rng=np.random.default_rng(4);np.save(p/'image.npy',rng.random((32,32)))
            counts=sparse.csc_matrix(np.array([[1,3,2],[2,4,1],[10,20,30]],dtype=np.int32))
            with h5py.File(p/'matrix.h5','w') as f:
                m=f.create_group('matrix')
                for k,v in [('data',counts.data),('indices',counts.indices),('indptr',counts.indptr),('shape',counts.shape),('barcodes',[b'a',b'b',b'c'])]:m.create_dataset(k,data=v)
                m.create_group('features').create_dataset('name',data=[b'A',b'B',b'other'])
            pd.DataFrame(dict(cell_id=['c','b','a'],x_centroid=[18.,2.,1.],y_centroid=[18.,2.,1.])).to_csv(p/'cells.csv',index=False)
            row=dict(patient='P',slide='S',registration_reviewed=True,coordinate_source='fixture',pixel_um=1.,origin_um=[0,0],image='image.npy',matrix='matrix.h5',cells='cells.csv');row['sha256']={k:digest(p/row[k]) for k in ('image','matrix','cells')};(p/'manifest.json').write_text(json.dumps([row]))
            s=list(XeniumSource(cfg).load(p/'manifest.json'))[0];self.assertEqual(s.counts.sum(0).tolist(),[6,7,60]);self.assertEqual(s.counts[0].tolist(),[4,6,30]);self.assertEqual(len(s.grid),4)
            rows=[]
            for j,e in enumerate(cfg['endpoints']):
                rows.append(pd.DataFrame(dict(slide=s.name,patient=s.patient,grid_x=s.grid[:,0],grid_y=s.grid[:,1],endpoint=e,depth=s.counts.sum(1),target_transcripts=s.counts[:,j])))
            t=pd.concat(rows);t.to_csv(p/'frozen.csv',index=False);verify_frozen_counts([s],p/'frozen.csv',cfg['endpoints'])
            t.iloc[0,t.columns.get_loc('depth')]+=1;t.to_csv(p/'frozen.csv',index=False)
            with self.assertRaises(ValueError):verify_frozen_counts([s],p/'frozen.csv',cfg['endpoints'])

if __name__=='__main__':unittest.main()
