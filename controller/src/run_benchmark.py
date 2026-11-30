"""Sequential, restart-auditable development sweep with paired native control."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from accounting import compare


def main(args):
    if args.out.exists():raise FileExistsError('Preserve existing run; use a new group')
    args.out.mkdir(parents=True)
    root=Path(__file__).resolve().parents[1]
    source=root/'src'
    plan=[]
    for p in ['native','reactive','fixed_setback','fixed_precool']:
        plan.append({'id':p,'policy':p,'budget':.25,'service_weight':0})
    for p in ['predictive_mean','predictive_scenario']:
        for penalty in [.1,1.,10.]:
            for w in [0.,2.]:plan.append({'id':f'{p}_penalty{penalty:g}_service{w:g}','policy':p,'budget':penalty,'service_weight':w})
    for p in ['daily_budget','visit_budget']:
        for budget in [.1,.25,.5,1.]:
            for w in [0.,2.]:plan.append({'id':f'{p}_budget{budget:g}_service{w:g}','policy':p,'budget':budget,'service_weight':w})
    status={'status':'verifying','pid':os.getpid(),'started_utc':datetime.now(timezone.utc).isoformat(),
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.glob('*.py'))},
        'plan':plan,'finished':[],'failed':[],'final_test_used':False,
        'evidence_scope':'Development sweep; 14 shared intervention dates, not 32 independent datasets',
        'assumptions':{'weather':'One Melbourne IWEC typical year','cost':'Illustrative TOU cost units, not actual billed currency',
                       'comfort':'22--25 C experimental air-temperature band; assumed PMV inputs',
                       'baseline_scope':'Common finite-action predictive implementations; not a reproduction of a published SOTA implementation'}}
    def save():
        temporary=args.out/'status.tmp';temporary.write_text(json.dumps(status,indent=2)+'\n')
        temporary.replace(args.out/'status.json')
    def execute(script,cmd,log):
        with (args.out/log).open('w') as stream:
            subprocess.run([sys.executable,str(source/script),*cmd],stdout=stream,stderr=subprocess.STDOUT,check=True)
    save()
    try:
        # Recheck the frozen model using this host's compiled EnergyPlus plant.
        commission=args.out/'commission_platform_check'
        execute('simulate.py',['--policy','commission','--out',str(commission),'--start','2020-01-06',
            '--control-start','2020-01-13','--control-end','2020-01-27','--end','2020-01-27',
            '--truth-offset-days','63','--seed','606'],'commission.log')
        validated=args.out/'thermal_platform_check'
        execute('validate_thermal.py',['--model',str(root/'data/controller_model_v1.json'),
            '--run',str(commission),'--out',str(validated)],'thermal_validation.log')
        status['status']='running';save()
        native=args.out/'native'
        for case in plan:
            status['active_case']=case['id'];save();wall=time.monotonic();out=args.out/case['id']
            try:
                execute('simulate.py',['--policy',case['policy'],'--out',str(out),'--budget',str(case['budget']),
                    '--service-weight',str(case['service_weight']),'--thermal',str(validated/'model.json')],case['id']+'.log')
                result=compare(out,native)
                status['finished'].append({'id':case['id'],'seconds':time.monotonic()-wall,'summary':result})
                print(json.dumps({'case':case['id'],'seconds':time.monotonic()-wall,'summary':result}),flush=True)
            except Exception:
                status['failed'].append({'id':case['id'],'traceback':traceback.format_exc()})
                if case['policy']=='native':raise
            save()
        status['status']='completed' if not status['failed'] else 'completed_with_failures'
    except Exception:
        status['status']='blocked_by_validation_or_execution';status['error']=traceback.format_exc();raise
    finally:
        status['ended_utc']=datetime.now(timezone.utc).isoformat();save()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args())
