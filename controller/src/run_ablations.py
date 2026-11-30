"""Forecast-component ablation; all control settings remain fixed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from accounting import compare


def main(args):
    root=Path(__file__).resolve().parents[1]
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    native=args.benchmark/'native'
    if not (native/'summary.json').exists():raise RuntimeError('Paired native run must be complete')
    state={'status':'running','pid':os.getpid(),'comparison':'Forecast only; fixed controller settings',
        'final_test_used':False,'finished':[],'failed':[],'concurrency':'Runs may overlap the primary sweep; timing is not a controlled hardware benchmark'}
    def save():
        p=args.out/'status.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(args.out/'status.json')
    save()
    for policy,budget in [('predictive_scenario',1.),('visit_budget',.25)]:
        for forecast in ['logistic','calendar','persistence']:
            name=f'{policy}_{forecast}';state['active_case']=name;save();out=args.out/name
            try:
                with (args.out/(name+'.log')).open('w') as log:
                    subprocess.run([sys.executable,str(root/'src/simulate.py'),'--policy',policy,'--out',str(out),
                        '--budget',str(budget),'--service-weight','2',
                        '--thermal',str(args.benchmark/'thermal_platform_check/model.json'),
                        '--forecast',str(root/'results/forecast_v1/07'/f'{forecast}_development_ns.npz')],stdout=log,stderr=subprocess.STDOUT,check=True)
                summary=compare(out,native)
                state['finished'].append({'id':name,'forecast':forecast,'summary':summary})
                print(json.dumps({'case':name,'summary':summary}),flush=True)
            except Exception:state['failed'].append({'id':name,'error':traceback.format_exc()})
            save()
    state['status']='completed' if not state['failed'] else 'completed_with_failures';save()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
