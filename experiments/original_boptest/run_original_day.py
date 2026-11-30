"""Run a fresh original BOPTEST day on Linux x86_64, using CPU only."""
from pathlib import Path
import argparse
import datetime as dt
import importlib
import json
import os
import platform
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--site',choices=['office','bestest'],default='office')
    p.add_argument('--worker-action',type=int,choices=[0,1,2])
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):
        sys.exit('Requires Linux x86_64. This original FMU cannot run natively on an Apple Silicon Mac. Use run_demo.py audit there; it audits saved results only.')
    if args.worker_action is not None:
        m=importlib.import_module('office_trial' if args.site=='office' else 'bestest_trial')
        m.run(194,args.worker_action,args.output)
        return
    import numpy as np
    from setup_emulators import main as setup
    print('Checking/downloading the original pinned FMUs and isolated Fortran library.',flush=True)
    setup()
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=ROOT/'runs'/f'{args.site}_{stamp}';out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env['LD_LIBRARY_PATH']=str(ROOT/'runtime/lib')+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    started=time.perf_counter()
    for action in [0,1,2]:
        print(f'Running day offset 194, action {action}: 48-hour warmup + 24-hour assessment.',flush=True)
        cmd=[sys.executable,str(Path(__file__)), '--site',args.site,'--worker-action',str(action),
             '--output',str(out/f'd194_a{action}.npz')]
        with (out/f'action_{action}.log').open('w') as fp:
            result=subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
        if result.returncode:
            sys.exit(f'Run failed. Inspect {out}/action_{action}.log')
    start,n,col=(9,5,8) if args.site=='office' else (6,1,4)
    rows=[];comparison=[]
    for action in [0,1,2]:
        path=out/f'd194_a{action}.npz'
        with np.load(path) as z:t=z['trajectory']
        assert np.isfinite(t).all()
        h=t[:,0];score=h>=0;event=(h>=2)&(h<6)
        assert score.sum()==288 and event.sum()==48
        assert np.allclose(np.diff(h),1/12)
        temp,lo,hi,occ=np.split(t[score,start:start+4*n],4,axis=1)
        exposure=((np.maximum(lo-temp,0)+np.maximum(temp-hi,0))*(occ>0)).sum(axis=0)/12
        energy=float(t[score,col].sum()/12);ev=float(t[event,col].sum()/12)
        if action==0:e0,v0,x0=energy,ev,exposure
        row=dict(action=action,total_kwh=energy,event_saving_kwh=v0-ev,
                 full_saving_kwh=e0-energy,worst_zone_added_Kh=float((exposure-x0).max()))
        rows.append(row)
        with np.load(ROOT/'reference'/args.site/f'd194_a{action}.npz') as z:old=z['trajectory']
        assert t.shape==old.shape
        comparison.append(dict(action=action,maximum_absolute_trace_difference=float(np.max(np.abs(t-old))),
             close_to_archive=bool(np.allclose(t,old,rtol=1e-5,atol=1e-5))))
        print(json.dumps(row),flush=True)
    close=all(c['close_to_archive'] for c in comparison)
    report=dict(site=args.site,day_offset=194,fresh_simulation=True,
        elapsed_seconds=time.perf_counter()-started,platform=platform.platform(),
        python=sys.version,rows=rows,reference_comparison=comparison,
        archive_comparison_passed=close,comparison_rtol=1e-5,comparison_atol=1e-5,
        scope='Fresh CPU FMI runs of the original model; does not retrain neural models.')
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print('Results:',out)
    if not close:sys.exit('Fresh simulation completed but differs from the archive beyond the declared tolerance. Inspect verification.json before claiming reproduction.')
    print('PASS: fresh simulation, time grid, finite outputs and comparison with archived traces.')


if __name__=='__main__':main()
