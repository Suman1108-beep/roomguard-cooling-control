"""Commission a block-bootstrap thermal/power surrogate and gate rollouts.

Fit only the commissioning run. Validation uses its final four days and disjoint
action excitation; never the controller evaluation outcome or final occupancy test.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from accounting import read
from control import thermal_features,weather_path


def fit(args):
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    df,meta=read(args.run)
    mass=df[[f'temperature_before_{j}' for j in range(1,6)]].ewm(alpha=1/72,adjust=False).mean()
    weather_history={ts:(r.outdoor_before,r.solar_before) for ts,r in df.iterrows()}
    active=df.loc[(df.index>=pd.Timestamp(meta['control_start'])) & (df.index<pd.Timestamp(meta['control_end']))]
    x=[];y=[]
    for ts,row in active.iterrows():
        t=row[[f'temperature_before_{j}' for j in range(1,6)]].to_numpy(dtype=float)
        last=row[[f'temperature_previous_{j}' for j in range(1,6)]].to_numpy(dtype=float)
        sp=row[[f'setpoint_{j}' for j in range(1,6)]].to_numpy(dtype=float)
        occ=row[[f'presence_{j}' for j in range(1,6)]].to_numpy(dtype=float)
        x.append(thermal_features(t,last,sp,occ,row.outdoor_before,row.solar_before,ts,mass.loc[ts].to_numpy()))
        y.append(np.r_[row[[f'temperature_after_{j}' for j in range(1,6)]].to_numpy(dtype=float)-t,row.hvac_kwh])
    x=np.asarray(x);y=np.asarray(y)
    cut=pd.Timestamp(meta['control_end'])-pd.Timedelta(days=4)
    train=active.index<cut;valid=~train
    mean=x[train].mean(0);scale=np.maximum(x[train].std(0),.01);xn=(x-mean)/scale
    days=np.array(active.index.date);train_days=np.unique(days[train]);models=[]
    for seed in [11,22,33,44,55]:
        rng=np.random.default_rng(seed);chosen=rng.choice(train_days,len(train_days),replace=True)
        idx=np.concatenate([np.flatnonzero((days==day)&train) for day in chosen])
        model=Ridge(alpha=args.alpha);model.fit(xn[idx],y[idx]);models.append(model)
    pred=np.mean([m.predict(xn[valid]) for m in models],axis=0)
    one=np.sqrt(np.mean((pred[:,:5]-y[valid,:5])**2,axis=0))
    energy_mae=float(np.mean(abs(pred[:,5]-y[valid,5])))
    # Validate three-hour free-running temperature predictions under the actual
    # held-out action and occupancy sequence; weather is persisted as online.
    roll=[];idxs=np.flatnonzero(valid)
    for i in idxs[::36]:
        if i+36>len(active):continue
        first=active.iloc[i];t=first[[f'temperature_before_{j}' for j in range(1,6)]].to_numpy(dtype=float)
        last=first[[f'temperature_previous_{j}' for j in range(1,6)]].to_numpy(dtype=float)
        mass_pred=mass.loc[active.index[i]].to_numpy(dtype=float)
        wf=weather_path(weather_history,active.index[i],first.outdoor_before,first.solar_before,36)
        for k in range(36):
            row=active.iloc[i+k];ts=active.index[i+k]
            sp=row[[f'setpoint_{j}' for j in range(1,6)]].to_numpy(dtype=float)
            occ=row[[f'presence_{j}' for j in range(1,6)]].to_numpy(dtype=float)
            f=(thermal_features(t,last,sp,occ,*wf[k],ts,mass_pred)-mean)/scale
            dy=np.mean([m.predict(f[None])[0] for m in models],axis=0)
            nxt=t+dy[:5];actual=row[[f'temperature_after_{j}' for j in range(1,6)]].to_numpy(dtype=float)
            roll.append({'time':str(ts),'step':k+1,'max_error_K':float(np.max(abs(nxt-actual))),'mae_K':float(np.mean(abs(nxt-actual)))})
            last,t=t,nxt
            mass_pred=mass_pred+(t-mass_pred)/72
    errors=np.array([r['max_error_K'] for r in roll])
    validation={'split_time':str(cut),'one_step_rmse_K':one.tolist(),'power_step_mae_kwh':energy_mae,
        'three_hour_rollout_mae_K':float(np.mean([r['mae_K'] for r in roll])),
        'three_hour_rollout_p95_worst_zone_error_K':float(np.quantile(errors,.95)),
        'gate_passed':bool(np.max(one)<.35 and np.quantile(errors,.95)<1.5 and np.isfinite(errors).all()),
        'gate_scope':'Engineering screen for a development run; not a robustness or comfort certificate',
        'weather_forecast':'Previous-day profile with a decaying present-observation correction; no future-weather access',
        'thresholds_preregistered':{'max_one_step_rmse_K':.35,'p95_worst_zone_rollout_error_K':1.5}}
    result={'coef':[m.coef_.tolist() for m in models],'intercept':[m.intercept_.tolist() for m in models],
        'mean':mean.tolist(),'scale':scale.tolist(),'validation':validation,
        'commissioning_run':str(args.run),'source_run_sha256':hashlib.sha256(Path(args.run,'run.json').read_bytes()).hexdigest(),
        'train_rows':int(train.sum()),'validation_rows':int(valid.sum()),'ridge_alpha':args.alpha,
        'feature_source_sha256':hashlib.sha256(Path(__file__).with_name('control.py').read_bytes()).hexdigest(),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out/'model.json').write_text(json.dumps(result,indent=2)+'\n')
    pd.DataFrame(roll).to_csv(args.out/'rollout_validation.csv',index=False)
    print(json.dumps(validation),flush=True)
    if not validation['gate_passed']:raise RuntimeError('Thermal model failed preregistered development gate')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--alpha',type=float,default=10.)
    fit(p.parse_args())
