"""Check a frozen model against a second commissioning action seed."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from accounting import read
from control import thermal_features,weather_path


def main(args):
    frozen=json.loads(args.model.read_text());coef=np.array(frozen['coef']);inter=np.array(frozen['intercept'])
    mean=np.array(frozen['mean']);scale=np.array(frozen['scale'])
    d,meta=read(args.run)
    mass=d[[f'temperature_before_{i}' for i in range(1,6)]].ewm(alpha=1/72,adjust=False).mean()
    hist={ts:(r.outdoor_before,r.solar_before) for ts,r in d.iterrows()}
    start=pd.Timestamp(frozen['validation']['split_time']);idxs=np.flatnonzero(d.index>=start)
    errors=[];power=[];one=[]
    for i in idxs:
        r=d.iloc[i];ts=d.index[i]
        def col(prefix):return r[[f'{prefix}_{j}' for j in range(1,6)]].to_numpy(dtype=float)
        f=(thermal_features(col('temperature_before'),col('temperature_previous'),col('setpoint'),col('presence'),r.outdoor_before,r.solar_before,ts,mass.loc[ts].to_numpy())-mean)/scale
        y=np.einsum('mof,f->mo',coef,f)+inter
        one.append(y.mean(0)[:5]-(col('temperature_after')-col('temperature_before')))
        power.append(y.mean(0)[5]-r.hvac_kwh)
    for i in idxs[::36]:
        if i+36>len(d):continue
        r=d.iloc[i];ts=d.index[i]
        t=r[[f'temperature_before_{j}' for j in range(1,6)]].to_numpy(dtype=float)
        last=r[[f'temperature_previous_{j}' for j in range(1,6)]].to_numpy(dtype=float)
        wm=mass.loc[ts].to_numpy(dtype=float).copy();wf=weather_path(hist,ts,r.outdoor_before,r.solar_before,36)
        for k in range(36):
            r=d.iloc[i+k];clock=d.index[i+k]
            sp=r[[f'setpoint_{j}' for j in range(1,6)]].to_numpy(dtype=float)
            occ=r[[f'presence_{j}' for j in range(1,6)]].to_numpy(dtype=float)
            f=(thermal_features(t,last,sp,occ,*wf[k],clock,wm)-mean)/scale
            pred=(np.einsum('mof,f->mo',coef,f)+inter).mean(0)
            nxt=t+pred[:5]
            actual=r[[f'temperature_after_{j}' for j in range(1,6)]].to_numpy(dtype=float)
            errors.append({'time':str(clock),'step':k+1,'max_error_K':float(max(abs(nxt-actual)))})
            last,t=t,nxt;wm=wm+(t-wm)/72
    rmse=np.sqrt(np.mean(np.asarray(one)**2,axis=0));p95=float(np.quantile([r['max_error_K'] for r in errors],.95))
    result={'model_sha256':hashlib.sha256(args.model.read_bytes()).hexdigest(),
        'validation_run':str(args.run),'action_seed':meta['seed'],'model_refitted':False,
        'one_step_rmse_K':rmse.tolist(),'three_hour_p95_worst_zone_error_K':p95,
        'power_step_mae_kwh':float(np.mean(abs(np.asarray(power)))),
        'gate_passed':bool(rmse.max()<.35 and p95<1.5),
        'scope':'Independent action seed in the same held-out calendar days; not a new climate validation'}
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    pd.DataFrame(errors).to_csv(args.out/'rollouts.csv',index=False)
    frozen['validation']['independent_action_seed_check']=result
    frozen['validation']['gate_passed']=bool(frozen['validation']['gate_passed'] and result['gate_passed'])
    (args.out/'model.json').write_text(json.dumps(frozen,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    if not result['gate_passed']:raise RuntimeError('Independent action-seed gate failed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
