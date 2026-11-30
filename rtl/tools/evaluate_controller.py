"""Frozen-model evaluation and trace export. Synthetic fixture evidence only."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roomguard.demo import POLICIES, rollout
from roomguard.learning import LearnedModel
from roomguard.plant import Faults


def write_csv(path, rows):
    with path.open('w', newline='') as fp:
        writer = csv.DictWriter(fp, list(rows[0])); writer.writeheader(); writer.writerows(rows)


def paired_group(model, seed, fault, keep=False):
    group, traces = [], {}
    for policy in POLICIES:
        trace = []
        row = rollout(model, policy, seed, fault, [], trace=trace)
        native = row if policy == 'native' else group[0]
        row['saved_kwh'] = native['energy_kwh'] - row['energy_kwh']
        row['savings_pct'] = 100 * row['saved_kwh'] / native['energy_kwh']
        row['extra_kh'] = max(row[f'zone{z}_exposure_kh'] - native[f'zone{z}_exposure_kh'] for z in range(2))
        row['breach'] = int(row['extra_kh'] > .25)
        row['absolute_worst_zone_kh'] = max(row[f'zone{z}_exposure_kh'] for z in range(2))
        for z in range(2):
            row[f'final_air_z{z}_c'] = trace[-1][f'temperature_end_z{z}_c']
            row[f'final_mass_z{z}_c'] = trace[-1][f'mass_end_z{z}_c']
        row['final_air_difference_max_k'] = max(row[f'final_air_z{z}_c'] - native[f'final_air_z{z}_c'] for z in range(2))
        row['final_mass_difference_max_k'] = max(row[f'final_mass_z{z}_c'] - native[f'final_mass_z{z}_c'] for z in range(2))
        # Logged interval energies/exposures must reconstruct all reported totals.
        np.testing.assert_allclose(sum(t['energy_kwh'] for t in trace), row['energy_kwh'], atol=1e-12)
        for z in range(2):
            np.testing.assert_allclose(sum(t[f'exposure_z{z}_kh'] for t in trace), row[f'zone{z}_exposure_kh'], atol=1e-12)
        row['event_saved_kwh'] = sum(t['energy_kwh'] for t in traces.get('native',trace) if 14 <= t['hour'] < 18) - sum(t['energy_kwh'] for t in trace if 14 <= t['hour'] < 18)
        group.append(row)
        if keep or policy == 'native': traces[policy] = trace
    return group, traces if keep else {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--days', type=int, default=100)
    p.add_argument('--output', default='results/controller_evaluation')
    args = p.parse_args()
    out = ROOT / args.output; out.mkdir(parents=True, exist_ok=True)
    (out/'traces').mkdir(exist_ok=True)
    modelpath = ROOT/'results/cpu_model.json'
    model = LearnedModel.load(modelpath)
    original_meta = json.loads((ROOT/'results/run_metadata.json').read_text())
    faults = {k:Faults(**v) for k,v in original_meta['fault_scenarios'].items()}
    faults['stress'] = Faults(noise_k=.3, bias_k=-.4, drop_probability=.2,
        false_vacancy_probability=.35, false_presence_probability=.1,
        command_loss_probability=.2, delay_steps=2)
    protocol = dict(status='frozen_before_fresh_evaluation',
        scope='synthetic_two_zone_fixture_not_independent_building_validation',
        model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                      for f in sorted((ROOT/'roomguard').glob('*.py'))},
        seed_start=91000, days_per_scenario=args.days, policies=POLICIES,
        scenarios={k:vars(v) for k,v in faults.items()},
        model_retuned=False, margins_retuned=False, exposure_limit_kh=.25,
        evaluation_window='00:00-24:00, with 14:00-18:00 requested intervention',
        first_trace_seed=91000, worst_trace_rule='largest additional exposure for ensemble_fixed in stress',
        confidence_intervals='2000 paired seed resamples within each scenario; descriptive of fixture distribution only')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    # Replay existing cases before extending the data, to check the logging change.
    with (ROOT/'results/engineering_day_results.csv').open() as fp: old=list(csv.DictReader(fp))
    checked=0
    for scenario in ('ideal','imperfect'):
        for seed in range(90000,90004):
            group,_=paired_group(model,seed,faults[scenario])
            for row in group:
                prior=next(r for r in old if r['scenario']==scenario and r['policy']==row['policy'] and int(r['seed'])==seed)
                for key in ['energy_kwh','zone0_exposure_kh','zone1_exposure_kh','applied_zone_minutes','saved_kwh','extra_kh']:
                    np.testing.assert_allclose(row[key],float(prior[key]),rtol=1e-10,atol=1e-10)
                checked+=1
    print(f'Original {checked} trajectories reproduced; trace sums match totals.',flush=True)
    all_rows=[]; start=time.monotonic()
    for scenario,fault in faults.items():
        for day in range(args.days):
            seed=91000+day
            group,traces=paired_group(model,seed,fault,keep=day==0)
            for row in group:
                row['scenario']=scenario;all_rows.append(row)
            if traces:
                for policy,trace in traces.items():
                    write_csv(out/'traces'/f'{scenario}_{seed}_{policy}.csv',trace)
            if (day+1)%10==0:
                print(f'{scenario}: {day+1}/{args.days} paired days completed',flush=True)
    write_csv(out/'daily_results.csv',all_rows)
    worst=max((r for r in all_rows if r['scenario']=='stress' and r['policy']=='ensemble_fixed'),key=lambda r:r['extra_kh'])
    _,traces=paired_group(model,worst['seed'],faults['stress'],keep=True)
    for policy,trace in traces.items():
        write_csv(out/'traces'/f"stress_worst_{worst['seed']}_{policy}.csv",trace)
    rng=np.random.default_rng(220011)
    summary=[]
    for scenario in faults:
        native=[r for r in all_rows if r['scenario']==scenario and r['policy']=='native']
        baseline=np.array([r['energy_kwh'] for r in native])
        samples=rng.integers(0,args.days,(2000,args.days))
        for policy in POLICIES:
            rows=[r for r in all_rows if r['scenario']==scenario and r['policy']==policy]
            gain=np.array([r['saved_kwh'] for r in rows])
            resampled=100*gain[samples].sum(1)/baseline[samples].sum(1)
            summary.append(dict(scenario=scenario,policy=policy,days=len(rows),
                savings_pct=100*gain.sum()/baseline.sum(),
                ci95_low_pct=float(np.percentile(resampled,2.5)),ci95_high_pct=float(np.percentile(resampled,97.5)),
                saved_kwh_per_day=float(gain.mean()),
                breaches=sum(r['breach'] for r in rows),
                positive_savings_within_budget_days=sum(r['saved_kwh']>0 and not r['breach'] for r in rows),
                median_extra_kh=float(np.median([r['extra_kh'] for r in rows])),
                max_extra_kh=max(r['extra_kh'] for r in rows),
                mean_absolute_worst_zone_kh=float(np.mean([r['absolute_worst_zone_kh'] for r in rows])),
                applied_zone_minutes_per_day=float(np.mean([r['applied_zone_minutes'] for r in rows])),
                event_saved_kwh_per_day=float(np.mean([r['event_saved_kwh'] for r in rows])),
                final_mass_difference_max_k=max(r['final_mass_difference_max_k'] for r in rows)))
    write_csv(out/'summary.csv',summary)
    meta=dict(protocol=protocol,original_trajectories_reproduced=checked,
              new_daily_trajectories=len(all_rows),elapsed_seconds=time.monotonic()-start,
              selected_worst_stress_seed=worst['seed'],worst_extra_kh=worst['extra_kh'],
              evidence='synthetic_fixture_only',physical_fpga=False,
              rtl_in_thermal_loop=False,whole_day_boundary_complete_recovery_proven=False)
    (out/'evaluation_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({k:v for k,v in meta.items() if k!='protocol'},indent=2),flush=True)


if __name__=='__main__':main()
