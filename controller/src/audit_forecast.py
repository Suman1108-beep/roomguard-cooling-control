"""Add a weekly calendar baseline and paired week-block development intervals."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize


def stamp(part):
    # The archived development_v2 preparation used pandas microseconds.
    # Explicit conversion here preserves that original artifact unchanged.
    return pd.to_datetime(part['time'],unit='us')


def bucket(index):
    return index.dayofweek.to_numpy()*96+index.hour.to_numpy()*4+index.minute.to_numpy()//15


def calendar(part,lookup):
    t=stamp(part)
    return np.column_stack([lookup[bucket(t+pd.Timedelta(minutes=5*h))] for h in range(1,37)])


def audit(args):
    rows=[]
    for study in ['07','10','30']:
        parts={name:dict(np.load(args.data/study/f'{name}.npz')) for name in ['train','calibration','development']}
        train=parts['train'];cal=parts['calibration'];dev=parts['development']
        b=bucket(stamp(train)+pd.Timedelta(minutes=5));base=float(train['y'][:,0].mean())
        totals=np.bincount(b,minlength=672);positives=np.bincount(b,weights=train['y'][:,0],minlength=672)
        lookup=(positives+2*base)/(totals+2)
        raw=logit(np.clip(calendar(cal,lookup),1e-6,1-1e-6))
        def loss(z):
            u=raw/np.exp(z[0])+z[1]
            return np.mean(np.logaddexp(0,u)-cal['y']*u)
        opt=minimize(loss,[0.,0.],method='Nelder-Mead',options={'maxiter':200})
        if not opt.success:raise RuntimeError(opt.message)
        cp=expit(logit(np.clip(calendar(dev,lookup),1e-6,1-1e-6))/np.exp(opt.x[0])+opt.x[1])
        nn=dict(np.load(args.forecast/study/'development_predictions_ns.npz'))
        logistic=dict(np.load(args.forecast/study/'logistic_development_ns.npz'))
        np.testing.assert_array_equal(nn['time'],stamp(dev).as_unit('ns').asi8)
        predictions={'neural_ensemble':nn['p'],'logistic':logistic['p'],'calendar':cp,
                     'persistence':np.repeat(dev['x'][:,0:1],36,axis=1)}
        times=stamp(dev);weeks=(times.normalize()-pd.to_timedelta(times.dayofweek,unit='d')).asi8
        group,which=np.unique(weeks,return_inverse=True);counts=np.bincount(which)
        for name,p in predictions.items():
            for h in [2,5,11,23,35]:
                error=(p[:,h]-dev['y'][:,h])**2
                diff=(nn['p'][:,h]-dev['y'][:,h])**2-error
                totals=np.bincount(which,weights=diff)
                rng=np.random.default_rng(991);sample=rng.integers(0,len(group),size=(2000,len(group)))
                ci=np.quantile(totals[sample].sum(1)/counts[sample].sum(1),[.025,.975])
                rows.append({'study':study,'method':name,'horizon_minutes':(h+1)*5,
                    'brier':float(error.mean()),'paired_neural_minus_method':float(diff.mean()),
                    'week_block_ci_low':float(ci[0]),'week_block_ci_high':float(ci[1]),
                    'weeks':len(group),'origins':len(dev['y']),
                    'status':'development only; intervals with few weeks are exploratory'})
        (args.forecast/study/'calendar_baseline.json').write_text(json.dumps({'lookup':lookup.tolist(),
            'temperature':float(np.exp(opt.x[0])),'intercept':float(opt.x[1]),'calendar_bin_minutes':15,
            'training_data_only':True},indent=2)+'\n')
    pd.DataFrame(rows).to_csv(args.forecast/'forecast_comparison.csv',index=False)
    print(pd.DataFrame(rows).query('horizon_minutes==60').to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--forecast',type=Path,required=True)
    audit(p.parse_args())
