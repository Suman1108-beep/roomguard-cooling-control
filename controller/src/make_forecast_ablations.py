"""Same forecast origins and targets, alternate causal prediction mechanisms."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from audit_forecast import calendar


def main(args):
    d=dict(np.load(args.data/'07/development.npz'))
    reference=dict(np.load(args.forecast/'07/development_predictions_ns.npz'))
    c=json.loads((args.forecast/'07/calendar_baseline.json').read_text())
    prediction=expit(logit(np.clip(calendar(d,np.array(c['lookup'])),1e-6,1-1e-6))/c['temperature']+c['intercept'])
    for name,p in [('calendar',prediction),('persistence',np.repeat(d['x'][:,0:1],36,axis=1))]:
        out=args.forecast/'07'/f'{name}_development_ns.npz'
        if out.exists():raise FileExistsError(out)
        np.savez_compressed(out,p=p.astype('float32'),room=d['room'],time=reference['time'])
    print(json.dumps({'status':'completed','future_labels_used':False,'alternatives':['calendar','persistence']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--forecast',type=Path,required=True)
    main(p.parse_args())
