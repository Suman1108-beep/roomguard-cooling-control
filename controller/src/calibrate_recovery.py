"""Empirical multistep temperature errors on commissioning development days.

Separate from training rows, but these days were previously used to validate
the thermal model. This is an engineering calibration, not an untouched test
or a conformal finite-sample guarantee under closed-loop distribution shift.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from accounting import read
from control import thermal_features, weather_path, H


def calibrate(model_path, run, out):
    if out.exists():
        raise FileExistsError(out)
    model = json.loads(model_path.read_text())
    coef, intercept = np.asarray(model['coef']), np.asarray(model['intercept'])
    mean, scale = np.asarray(model['mean']), np.asarray(model['scale'])
    d, meta = read(run)
    mass = d[[f'temperature_before_{j}' for j in range(1, 6)]].ewm(alpha=1/72, adjust=False).mean()
    history = {ts: (r.outdoor_before, r.solar_before) for ts, r in d.iterrows()}
    cut = pd.Timestamp(model['validation']['split_time'])
    errors = []
    # Non-overlapping three-hour windows within the four held-out commission days.
    for i in np.flatnonzero(d.index >= cut)[::H]:
        if i + H > len(d):
            continue
        row = d.iloc[i]; ts = d.index[i]
        t = row[[f'temperature_before_{j}' for j in range(1, 6)]].to_numpy(dtype=float)
        last = row[[f'temperature_previous_{j}' for j in range(1, 6)]].to_numpy(dtype=float)
        wm = mass.iloc[i].to_numpy().copy()
        weather = weather_path(history, ts, row.outdoor_before, row.solar_before, H)
        err = []
        for k in range(H):
            r = d.iloc[i+k]; clock = d.index[i+k]
            sp = r[[f'setpoint_{j}' for j in range(1, 6)]].to_numpy(dtype=float)
            occ = r[[f'presence_{j}' for j in range(1, 6)]].to_numpy(dtype=float)
            f = (thermal_features(t, last, sp, occ, *weather[k], clock, wm) - mean) / scale
            pred = (np.einsum('mof,f->mo', coef, f) + intercept).mean(axis=0)
            nxt = t + pred[:5]
            actual = r[[f'temperature_mean_{j}' for j in range(1, 6)]].to_numpy(dtype=float)
            err.append(actual - (t+nxt)/2)
            last, t = t, nxt
            wm += (t-wm)/72
        errors.append(err)
    errors = np.asarray(errors)
    # Each endpoint is a marginal empirical 95th percentile; they do not imply
    # simultaneous 95% coverage over rooms, horizons, visits or adaptive actions.
    upper = np.maximum(0, np.quantile(errors, .95, axis=0, method='higher'))
    lower = np.maximum(0, np.quantile(-errors, .95, axis=0, method='higher'))
    result = {'lower_temperature_error_K': lower.tolist(), 'upper_temperature_error_K': upper.tolist(),
        'quantile': .95, 'windows': len(errors), 'window_bins': H, 'split_time': str(cut),
        'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'run_sha256': hashlib.sha256((run/'run.json').read_bytes()).hexdigest(),
        'action_seed': meta['seed'], 'final_test_used': False,
        'scope': 'Empirical marginal temperature-error envelope on four prior commissioning validation days; not a closed-loop safety certificate'}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2)+'\n')
    np.savez_compressed(out.with_suffix('.npz'), errors=errors)
    print(json.dumps({k: v for k, v in result.items() if 'temperature_error' not in k}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ['model', 'run', 'out']:
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args(); calibrate(a.model, a.run, a.out)
