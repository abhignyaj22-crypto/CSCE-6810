import numpy as np
import pandas as pd
from .ingestion import digest, log


def verify_frozen_counts(slides, path, endpoints):
    expected=pd.read_csv(path,dtype={'slide':str,'patient':str})
    rows=[]
    for s in slides:
        for i,e in enumerate(endpoints):
            rows.append(pd.DataFrame(dict(slide=s.name,patient=s.patient,grid_x=s.grid[:,0],grid_y=s.grid[:,1],endpoint=e,depth=s.counts.sum(1),target_transcripts=s.counts[:,i])))
    keys=['slide','patient','grid_x','grid_y','endpoint'];cols=['depth','target_transcripts']
    actual=pd.concat(rows,ignore_index=True)
    expected=expected[keys+cols].sort_values(keys).reset_index(drop=True);actual=actual[keys+cols].sort_values(keys).reset_index(drop=True)
    if len(actual)!=len(expected) or actual.duplicated(keys).any() or expected.duplicated(keys).any() or not actual[keys].equals(expected[keys]) or not np.array_equal(actual[cols].to_numpy(),expected[cols].to_numpy()):
        raise ValueError('Frozen support, identities or counts differ; no matched Phase 10 claim')
    log(f'[frozen] matched {len(actual)} endpoint rows; reference_sha256={digest(path)}')


