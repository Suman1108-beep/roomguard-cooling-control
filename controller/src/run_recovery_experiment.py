"""Frozen prospective development comparison; never opens final test dates."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from accounting import compare


def main(out):
    if out.exists():
        raise FileExistsError(out)
    root=Path(__file__).resolve().parents[1]; source=root/'src'
    out.mkdir(parents=True)
    plan=[{'id':'native','policy':'native','budget':.25,'service_weight':0},
          {'id':'reactive','policy':'reactive','budget':.25,'service_weight':0}]
    for policy,budget in [('predictive_scenario',1),('visit_budget',.25),('recovery_predictive',1),('recovery_budget',.25)]:
        for weight in [2,6]:
            plan.append({'id':f'{policy}_b{budget:g}_w{weight:g}','policy':policy,'budget':budget,'service_weight':weight})
    for budget in [.1,.5]:
        plan.append({'id':f'recovery_budget_b{budget:g}_w2','policy':'recovery_budget','budget':budget,'service_weight':2})
    plan.append({'id':'recovery_nomargin_b0.25_w2','policy':'recovery_nomargin','budget':.25,'service_weight':2})
    inputs=[root/'data/controller_model_v1.json',root/'data/recovery_envelope_v2.json',
            root/'results/forecast_v1/07/development_predictions_ns.npz',
            root/'data/development_v2/07/presence_pretest.csv',root/'docs/RECOVERY_EXPERIMENT_V2.txt']
    status={'status':'running','pid':os.getpid(),'started_utc':datetime.now(timezone.utc).isoformat(),
        'plan':plan,'finished':[],'failed':[],'final_test_used':False,
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.glob('*.py'))},
        'input_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        'dates':{'start':'2020-02-05','control_start':'2020-02-12','control_end':'2020-02-22','end':'2020-02-24'},
        'scope':'Later development period in same plant and typical weather year; not external or final validation'}
    def save():
        tmp=out/'status.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(out/'status.json')
    save()
    try:
        for case in plan:
            status['active_case']=case['id'];save();wall=time.monotonic()
            try:
                cmd=[sys.executable,str(source/'simulate_recovery.py'),'--policy',case['policy'],
                     '--out',str(out/case['id']),'--budget',str(case['budget']),
                     '--service-weight',str(case['service_weight']),
                     '--thermal',str(root/'data/controller_model_v1.json')]
                for key,value in status['dates'].items():cmd.extend(['--'+key.replace('_','-'),value])
                with (out/(case['id']+'.log')).open('w') as log:
                    subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
                summary=compare(out/case['id'],out/'native')
                result={'id':case['id'],'seconds':time.monotonic()-wall,'summary':summary}
                status['finished'].append(result);print(json.dumps(result),flush=True)
            except Exception:
                status['failed'].append({'id':case['id'],'traceback':traceback.format_exc()})
                if case['policy']=='native':raise
            save()
        status['status']='completed' if not status['failed'] else 'completed_with_failures'
    except Exception:
        status['status']='execution_failed';status['error']=traceback.format_exc();raise
    finally:
        status['ended_utc']=datetime.now(timezone.utc).isoformat();save()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
