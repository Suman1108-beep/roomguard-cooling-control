#!/usr/bin/env python3
"""Reproduce evidence checks, RTL tests or a fresh building-control demonstration."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def new_output(kind):
    out = ROOT/'outputs'/f'{kind}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%fZ}'
    out.mkdir(parents=True, exist_ok=False)
    return out


def execute(command, cwd, log, env=None):
    print('Running:', log.name, flush=True)
    with log.open('w') as stream:
        result = subprocess.run(list(map(str,command)), cwd=cwd, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print('\n'.join(log.read_text(errors='replace').splitlines()[-60:]), file=sys.stderr)
        raise RuntimeError(f'Command failed ({result.returncode}). See {log}')


def verify(out):
    manifest = json.loads((ROOT/'provenance/release_manifest.json').read_text())
    for name, digest in manifest['sha256'].items():
        path=ROOT/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Released-file checksum mismatch: {name}')
    with (ROOT/'results/recovery/controller_comparison.csv').open() as fp:
        rows=list(csv.DictReader(fp))
    if len(rows)!=13 or len({r['case'] for r in rows})!=13:
        raise ValueError('Expected 13 distinct recovery cases')
    indexed={r['case']:r for r in rows}
    base=float(indexed['native']['hvac_kwh']); reference=indexed['predictive_scenario_b1_w2']
    primary=[]
    for row in rows:
        if abs(100*(base-float(row['hvac_kwh']))/base-float(row['saving_pct']))>1e-8:
            raise ValueError('Inconsistent energy saving: '+row['case'])
        event=float(row['event_saving_kwh']); energy=float(row['hvac_kwh']); breaches=int(row['visit_breaches_0.25'])
        re=float(reference['event_saving_kwh']); rk=float(reference['hvac_kwh']); rb=int(reference['visit_breaches_0.25'])
        passed=event>=re-1e-9 and energy<=rk+1e-9 and breaches<=rb and (event>re+1e-9 or energy<rk-1e-9 or breaches<rb)
        if passed != (row['passes_predeclared_primary_comparison']=='True'):
            raise ValueError('Inconsistent primary criterion: '+row['case'])
        if passed:primary.append(row['case'])
    if primary!=['visit_budget_b0.25_w6']:
        raise ValueError('Unexpected primary-comparison result')
    with (ROOT/'results/recovery/paired_event_days.csv').open() as fp:
        daily=list(csv.DictReader(fp))
    if len(daily)!=104:raise ValueError('Expected 13 x 8 event-day records')
    for row in daily:
        total=sum(float(row[k+'_saving_kwh']) for k in ['before_noon','precool','event','recovery','late'])
        if abs(total-float(row['full_day_saving_kwh']))>1e-8:
            raise ValueError('Energy-window decomposition does not balance')
    execute([sys.executable,'-m','unittest','discover','-s','tests','-v'],ROOT/'controller',out/'controller_tests.log')
    execute([sys.executable,'-m','unittest','discover','-s','tests','-v'],ROOT/'rtl',out/'rtl_reference_tests.log')
    return {'release_files_checked':len(manifest['sha256']),'recovery_cases':len(rows),
            'event_day_rows':len(daily),'primary_comparison_passes':primary,
            'scope':'Released-file integrity, aggregate accounting and unit tests; no new building simulation or raw-trace audit'}


def rtl(out):
    for tool in ['iverilog','vvp','verilator','yosys']:
        if not shutil.which(tool):raise RuntimeError(f'Missing {tool}; see docs/reproduction.md')
    source=out/'source'
    shutil.copytree(ROOT/'rtl',source,ignore=shutil.ignore_patterns('results','__pycache__','*.pyc'))
    execute([sys.executable,'-m','unittest','discover','-s','tests','-v'],source,out/'01_tests.log')
    execute([sys.executable,'-m','roomguard.demo','--output','results','--episodes','24','--test-days','4'],source,out/'02_fixture.log')
    execute([sys.executable,'tools/verify_rtl.py','--results','results'],source,out/'03_rtl.log')
    execute([sys.executable,'tools/verify_transport_rtl.py'],source,out/'04_transport.log')
    r=json.loads((source/'results/rtl_verification.json').read_text())
    t=json.loads((source/'results/transport_verification.json').read_text())
    if r['status']!='passed' or t['status']!='passed':raise ValueError('RTL verification did not pass')
    sys.path.insert(0,str(ROOT/'scripts'))
    from plot_rtl import waveform_plot
    waveform_plot(out,source)
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Command supervisor verification</title><style>body{font:16px/1.6 system-ui;max-width:1050px;margin:35px auto;padding:20px}img{width:100%}</style><h1>Command supervisor verification</h1><p>Fresh synthetic controller frames, RTL replay, packet and watchdog tests, selector properties and generic synthesis. No physical board or five-zone thermal loop is involved.</p><img src="rtl_waveforms.png" alt="Command, acceptance and fault signals"><p>Action 0 releases the override; action 7 identifies a registered command. Horizontal axes count simulated testbench cycles, not physical clock frequency.</p><p><a href="source/results/rtl/transport.vcd">Raw VCD</a> | <a href="status.json">Execution record</a></p>')
    return {'rtl':r,'transport':t,'physical_board_used':False,'rtl_drives_new_controller':False}


def controller(out):
    engine=Path(os.environ.get('ENERGYPLUS_ROOT','')).expanduser().resolve()
    if not (engine/'pyenergyplus/api.py').is_file():
        raise RuntimeError('Set ENERGYPLUS_ROOT to EnergyPlus 26.2.0; see docs/reproduction.md')
    project=ROOT/'controller'
    needed=['data/building/melbourne_design_days.epJSON','data/weather/AUS_VIC.Melbourne.948660_IWEC.epw',
            'data/development_v2/07/presence_pretest.csv','results/forecast_v1/07/development_predictions_ns.npz']
    missing=[name for name in needed if not (project/name).is_file()]
    if missing:raise RuntimeError('Prepare external inputs first. Missing: '+', '.join(missing))
    env=os.environ.copy();env.update(ENERGYPLUS_ROOT=str(engine),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    execute([sys.executable,'-m','unittest','discover','-s','tests','-v'],project,out/'protocol_tests.log',env)
    sys.path.insert(0,str(project/'src'))
    from accounting import compare,read
    plan=[('native','native',.25),('scenario','predictive_scenario',1),('episode','visit_budget',.25),('recovery','recovery_predictive',1)]
    rows=[]
    for name,policy,budget in plan:
        execute([sys.executable,project/'src/simulate_recovery.py','--policy',policy,'--budget',budget,'--service-weight',6,
                 '--thermal',project/'data/controller_model_v1.json','--start','2020-02-05','--control-start','2020-02-12',
                 '--control-end','2020-02-13','--end','2020-02-15','--out',out/name],project,out/f'{name}.log',env)
        execute([sys.executable,project/'src/verify_run.py','--run',out/name],project,out/f'{name}_verification.log',env)
        result=compare(out/name,out/'native');result['case']=name;rows.append(result)
        print(f"PASS {name}: {result['saving_pct']:.3f}% full-period HVAC saving; {result['visit_breaches']['0.25']} episodes above 0.25 K h",flush=True)
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    traces={name:read(out/name)[0] for name,_,_ in plan};day=traces['native'].loc['2020-02-12'];hour=day.index.hour+day.index.minute/60
    room=next(j for j in range(1,6) if day.loc[(hour>=14)&(hour<18),f'presence_{j}'].sum()*5>=60)
    fig,axes=plt.subplots(3,1,figsize=(8,6),sharex=True)
    labels=['Native','Scenario','Episode budget','Recovery-aware']
    for (name,_,_),label in zip(plan,labels):
        t=traces[name].loc[day.index]
        axes[0].plot(hour,t[f'temperature_mean_{room}'],label=label,lw=1)
        axes[1].plot(hour,t.hvac_kwh*12,lw=1)
        axes[2].plot(hour,(day.hvac_kwh-t.hvac_kwh).cumsum(),lw=1)
    axes[0].axhspan(22,25,color='#eeeeee',zorder=-3)
    for ax,label in zip(axes,['Room air (C)','HVAC (kW)','Saving (kWh)']):
        ax.axvspan(14,18,color='#ecd6ae',alpha=.35,zorder=-2);ax.set_ylabel(label);ax.set_xlim(0,24);ax.grid(axis='y',alpha=.2)
    axes[-1].set_xlabel(f'12 February 2020, local hour | Room {room}');axes[0].legend(ncol=4,fontsize=8,frameon=False)
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(out/f'curves.{ext}',dpi=200)
    plt.close(fig)
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['case'],f"{r['saving_pct']:.3f}",f"{r['event_saving_kwh']:.3f}",r['visit_breaches']['0.25']])+'</tr>' for r in rows)
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Cooling controller simulation</title><style>body{font:16px/1.6 system-ui;max-width:1050px;margin:35px auto;padding:20px}td,th{padding:9px;border-bottom:1px solid #ddd}img{width:100%}</style><h1>Cooling controller simulation</h1><p>Four fresh simulations: seven common initialization days, one intervention day, two subsequent recovery days. CPU only. This demonstration is separate from the eight-event research result.</p><table><tr><th>Controller</th><th>Full-period saving (%)</th><th>Event reduction (kWh)</th><th>Episodes above 0.25 K h</th></tr>'+table+'</table><img src="curves.png" alt="Temperature, power and cumulative savings"><p>The curve covers the displayed day; the table also includes subsequent recovery. Exposure limits are experimental, not an ASHRAE 55 certification. No physical FPGA drives this simulation.</p><p><a href="summary.csv">Results</a> | <a href="status.json">Verification record</a></p>')
    return {'runs':4,'intervention_days':1,'recovery_days':2,'gpu_used':False,'physical_board_used':False,'final_test_used':False,
            'scope':'New one-day demonstration; not the eight-event research comparison'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['verify','rtl','controller','original'])
    parser.add_argument('--site',choices=['office','bestest'],default='bestest')
    args=parser.parse_args()
    out=new_output(args.mode);started=time.monotonic()
    status={'passed':False,'mode':args.mode}
    try:
        if args.mode=='original':
            execute([sys.executable,'run_original_day.py','--site',args.site],ROOT/'experiments/original_boptest',out/'original.log')
            details={'site':args.site,'fresh_simulation':True,'scope':'Original scheduled-occupancy BOPTEST study'}
        else:details=globals()[args.mode](out)
        status.update(details,passed=True)
    except Exception as exc:
        status['error']=str(exc);raise
    finally:
        status['seconds']=time.monotonic()-started
        (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
        print('PASS' if status['passed'] else 'FAILED',out,flush=True)


if __name__=='__main__':main()
