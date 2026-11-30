"""Prepare chronological development partitions; never export final-test labels.

The latest completed five-minute presence bin is observed. Targets start in the
following bin. Unknown bins and split-crossing target sequences are discarded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HORIZON = 36
HISTORY = 24
VALUE = 'Occupancy_Measurement[0-Unoccupied;1-Occupied]'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def boundaries(study, start, end):
    if study == '07':
        return {'train': [('2019-10-07', '2019-11-18')],
                'validation': [('2019-11-18', '2019-11-25')],
                'calibration': [('2019-11-25', '2019-12-02')],
                'development': [('2019-12-02', '2019-12-16'), ('2020-01-27', '2020-02-24')],
                'vacant_period_diagnostic': [('2019-12-16', '2020-01-27')],
                'sealed_test': [('2020-02-24', '2020-03-23')]}
    # Fractions use timestamp extent, never occupancy values or model outcomes.
    days = (end.normalize() - start.normalize()).days + 1
    cuts = [start.normalize() + pd.Timedelta(days=int(days*f)) for f in (0,.5,.6,.7,.8,1)]
    return {name: [(str(a), str(b))] for name,a,b in zip(
        ['train','validation','calibration','development','sealed_test'], cuts[:-1], cuts[1:])}


def read_grid(path, study):
    df = pd.read_csv(path)
    df['Date_Time'] = pd.to_datetime(df.Date_Time, format='%Y-%m-%d %H:%M')
    if df.Building_ID.nunique() != 1:
        raise ValueError('Reader requires one building')
    splits = boundaries(study, df.Date_Time.min(), df.Date_Time.max())
    seal = pd.Timestamp(splits['sealed_test'][0][0])
    df = df.loc[df.Date_Time < seal].copy()
    duplicates = df.duplicated(['Room_ID','Date_Time'],keep=False)
    # Repeated timestamps have ambiguous sampling semantics. Keep them unknown,
    # even when duplicate values agree, rather than silently double-counting.
    duplicate_rows = int(duplicates.sum())
    df.loc[duplicates,VALUE] = np.nan
    df = df.drop_duplicates(['Room_ID','Date_Time'])
    df[VALUE] = df[VALUE].replace(-999, np.nan)
    if not df[VALUE].dropna().isin([0,1]).all():
        raise ValueError('Unexpected binary-presence code')
    wide = df.pivot(index='Date_Time', columns='Room_ID', values=VALUE).sort_index()
    # Final-test values are neither transformed nor included in label summaries.
    wide = wide.loc[wide.index < seal]
    if study == '07':
        wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq='5min'))
    else:
        # Any presence in a complete five-minute bin. Incomplete bins stay unknown.
        grouped = wide.resample('5min', closed='left', label='left')
        wide = grouped.max().where(grouped.count() == 5)
    wide.attrs['duplicate_rows_marked_unknown'] = duplicate_rows
    return wide, splits


def features(series):
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    lag = np.full((n, HISTORY), np.nan)
    for j in range(HISTORY):
        lag[j:,j] = vals[:n-j]
    # Clock of the next (as-yet unobserved) bin, known at decision time.
    ts = series.index + pd.Timedelta(minutes=5)
    hour = ts.hour.to_numpy() + ts.minute.to_numpy()/60
    dow = ts.day_of_week.to_numpy()
    duration = np.zeros(n)
    for i in range(1,n):
        if np.isfinite(vals[i]) and vals[i] == vals[i-1]:
            duration[i] = min(duration[i-1]+1, 288)
    calendar = np.column_stack([np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24),
        np.sin(4*np.pi*hour/24),np.cos(4*np.pi*hour/24),
        *[(dow==d).astype(float) for d in range(7)], np.log1p(duration)/np.log(289)])
    return np.column_stack([lag,calendar]).astype('float32')


def targets(series):
    vals = series.to_numpy(dtype='float32')
    out = np.full((len(vals), HORIZON), np.nan, dtype='float32')
    for h in range(1,HORIZON+1):
        out[:-h,h-1] = vals[h:]
    return out


def split_mask(index, ranges, horizon=HORIZON):
    result = np.zeros(len(index), dtype=bool)
    for a,b in ranges:
        # Last target and all feature bins remain inside this partition.
        result |= ((index-pd.Timedelta(minutes=5*(HISTORY-1)) >= pd.Timestamp(a)) &
                   (index+pd.Timedelta(minutes=5*horizon) < pd.Timestamp(b)))
    return result


def prepare(source_root, out):
    if out.exists():
        raise FileExistsError('Choose a fresh output directory')
    out.mkdir(parents=True)
    audit = {'final_test_exported': False, 'horizon_bins': HORIZON, 'history_bins': HISTORY,
             'observation_semantics': 'Features end at last completed bin; next bin is target 1',
             'source_doi': '10.6084/m9.figshare.16920118.v6', 'timestamp_unit':'ns', 'studies': {}}
    for study in ['07','10','30']:
        source = source_root/study/'Occupancy_Measurement.csv'
        wide, splits = read_grid(source, study)
        d = out/study; d.mkdir()
        wide.to_csv(d/'presence_pretest.csv', index_label='bin_start')
        report = {'sha256':sha(source),'splits':splits,'rooms':list(map(int,wide.columns)),
                  'duplicate_rows_marked_unknown':wide.attrs['duplicate_rows_marked_unknown'],
                  'aggregation': 'original five-minute samples' if study=='07' else 'any presence across five valid one-minute samples',
                  'missing_bins_pretest':int(wide.isna().sum().sum()), 'partitions':{}}
        cache = {r:(features(wide[r]),targets(wide[r])) for r in wide.columns}
        for name,ranges in splits.items():
            if name == 'sealed_test':
                continue
            mask = split_mask(wide.index, ranges)
            parts = {k:[] for k in ('x','y','room','time')}
            for room,(x,y) in cache.items():
                valid = mask & np.isfinite(x).all(1) & np.isfinite(y).all(1)
                parts['x'].append(x[valid]); parts['y'].append(y[valid])
                parts['room'].append(np.full(valid.sum(),room,dtype='int16'))
                parts['time'].append(wide.index[valid].as_unit('ns').asi8)
            packed = {k:np.concatenate(v) for k,v in parts.items()}
            if len(packed['x']) == 0:
                raise ValueError(f'No usable samples: {study} {name}')
            if name in ('train','validation','calibration') and len(np.unique(packed['y'])) != 2:
                raise ValueError(f'One-class {name}: {study}')
            np.savez_compressed(d/f'{name}.npz', **packed)
            report['partitions'][name] = {'rows':len(packed['x']),
                'positive_fraction_next_bin':float(packed['y'][:,0].mean()),
                'rooms':int(len(np.unique(packed['room'])))}
        audit['studies'][study] = report
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args(); prepare(args.source,args.out)
