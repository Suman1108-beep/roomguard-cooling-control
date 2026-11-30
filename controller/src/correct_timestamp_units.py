"""Preserve original training outputs; explicitly convert their pandas-us clocks.

Model inputs, targets, probabilities and all reported forecast metrics stay equal.
Every corrected origin must match a source CSV timestamp. No model is retrained.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main(root,data):
    corrections=[]
    for study in ['07','10','30']:
        valid=pd.read_csv(data/study/'presence_pretest.csv',index_col=0,parse_dates=True).index
        for name in ['development_predictions','logistic_development']:
            path=root/study/f'{name}.npz';dst=path.with_name(name+'_ns.npz')
            if dst.exists():raise FileExistsError(dst)
            packed=dict(np.load(path));original=packed['time'].copy()
            if np.max(abs(original))>=10**17:raise ValueError('Input does not have expected microsecond units')
            stamps=pd.to_datetime(original,unit='us')
            if not stamps.isin(valid).all():raise ValueError('Clock does not match source CSV')
            packed['time']=stamps.as_unit('ns').asi8
            np.testing.assert_array_equal(pd.to_datetime(packed['time'],unit='ns').as_unit('us').asi8,original)
            np.savez_compressed(dst,**packed)
            corrections.append({'original':str(path),'corrected':str(dst),
                'original_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'corrected_sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),
                'from_unit':'us','to_unit':'ns','rows':len(original),'probabilities_unchanged':True})
    (root/'timestamp_correction.json').write_text(json.dumps(corrections,indent=2)+'\n')
    print(json.dumps({'files_corrected':len(corrections),'metrics_unchanged':True}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    a=p.parse_args();main(a.root,a.data)
