"""Prepare ROBOD v7 for external development evaluation of frozen forecasters.

No ROBOD labels are used to fit or calibrate those models. The final 20% of each
room's calendar remains sealed. Five-minute presence is the dataset's label.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from prepare_data import features,targets


def main(args):
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    parts={k:[] for k in ['x','y','room','time']};rooms=[]
    with zipfile.ZipFile(args.zip) as archive:
        for room in range(1,6):
            d=pd.read_csv(io.BytesIO(archive.read(f'combined_Room{room}.csv')))
            ts=pd.DatetimeIndex(pd.to_datetime(d.timestamp,format='%Y-%m-%d %H:%M %z'))
            cut=ts.min().normalize()+pd.Timedelta(days=int(((ts.max().normalize()-ts.min().normalize()).days+1)*.8))
            mask=ts<cut
            # Sealed labels are dropped before validity checks or statistics.
            s=pd.Series(pd.to_numeric(d.loc[mask,'occupant_presence [binary]'],errors='coerce').to_numpy(),index=ts[mask])
            s=s.where(s.isin([0,1]));duplicates=s.index.duplicated(keep=False)
            s.loc[duplicates]=np.nan;s=s.loc[~s.index.duplicated()]
            s=s.reindex(pd.date_range(s.index.min(),s.index.max(),freq='5min'))
            x=features(s);y=targets(s);valid=np.isfinite(x).all(1)&np.isfinite(y).all(1)
            parts['x'].append(x[valid]);parts['y'].append(y[valid]);parts['room'].append(np.full(valid.sum(),room,dtype='int16'))
            parts['time'].append(s.index[valid].as_unit('ns').asi8)
            rooms.append({'room':room,'development_end_exclusive':str(cut),'valid_origins':int(valid.sum()),
                          'missing_pretest_bins':int(s.isna().sum()),'positive_fraction_pretest':float(s.mean())})
    np.savez_compressed(args.out/'external_development.npz',**{k:np.concatenate(v) for k,v in parts.items()})
    report={'dataset':'ROBOD v7','article':'https://figshare.com/articles/dataset/19234530/7',
        'archive_sha256':hashlib.sha256(args.zip.read_bytes()).hexdigest(),'rooms':rooms,
        'licence':'CC BY 4.0 according to saved figshare metadata','source_time_zone':'UTC+08:00',
        'time_unit':'ns','final_20_percent_exported':False,'target_model_fit_or_calibration':False,
        'scope':'External development evaluation, not a sealed final benchmark'}
    (args.out/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--zip',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
