"""Measured-presence replay in an independent EnergyPlus plant.

Commissioning uses recorded training-period presence, shifted by whole weeks.
Evaluation replays the source's actual calendar. No test-set records are loaded.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import pandas as pd
from building import ROOT,ZONES,ELECTRIC_METERS,prepare_model
from control import ScenarioMPC,native
from recovery_control import RecoveryMPC


def simulate(args):
    engine=Path(os.environ['ENERGYPLUS_ROOT'])
    sys.path.insert(0,str(engine))
    from pyenergyplus.api import EnergyPlusAPI
    out=args.out
    if out.exists():raise FileExistsError(out)
    start=pd.Timestamp(args.start);begin=pd.Timestamp(args.control_start);end_control=pd.Timestamp(args.control_end);end=pd.Timestamp(args.end)
    building=prepare_model(out,start,end)
    weather=ROOT/'data/weather/AUS_VIC.Melbourne.948660_IWEC.epw'
    wide=pd.read_csv(ROOT/'data/development_v2/07/presence_pretest.csv',index_col=0,parse_dates=True)
    wide=wide.iloc[:,:5]
    # Predetermined 63-day mapping preserves weekdays in commissioning only.
    offset=pd.Timedelta(days=args.truth_offset_days)
    dt=pd.Timedelta(minutes=5)
    mpc=None
    if args.policy in ('recovery_budget','recovery_nomargin','recovery_predictive'):
        mpc=RecoveryMPC(args.thermal,args.forecast,ROOT/'data/development_v2/07/presence_pretest.csv',args.policy,args.budget,args.service_weight,calibration_path=args.calibration)
    elif args.policy in ('visit_budget','daily_budget','predictive_mean','predictive_scenario'):
        mpc=ScenarioMPC(args.thermal,args.forecast,ROOT/'data/development_v2/07/presence_pretest.csv',args.policy,args.budget,args.service_weight)
    api=EnergyPlusAPI();state=api.state_manager.new_state();ex=api.exchange
    api.runtime.set_console_output_status(state,False)
    temps={};counts={};occ={};cool={};environment={};completed=[];errors=[];last=None
    held=np.full(5,23.9);previous=None;diagnostic={}
    for zone in ZONES:
        ex.request_variable(state,'Zone Mean Air Temperature',zone)
        ex.request_variable(state,'Zone People Occupant Count',zone)
    for v in ['Site Outdoor Air Drybulb Temperature','Site Direct Solar Radiation Rate per Area']:
        ex.request_variable(state,v,'Environment')

    def init(s):
        if temps:return True
        if not ex.api_data_fully_ready(s):return False
        for j,z in enumerate(ZONES,1):
            temps[z]=ex.get_variable_handle(s,'Zone Mean Air Temperature',z)
            counts[z]=ex.get_variable_handle(s,'Zone People Occupant Count',z)
            occ[z]=ex.get_actuator_handle(s,'Schedule:Constant','Schedule Value',f'Presence room {j}')
            cool[z]=ex.get_actuator_handle(s,'Schedule:Compact','Schedule Value',f'Cooling room {j}')
        for v in ['Site Outdoor Air Drybulb Temperature','Site Direct Solar Radiation Rate per Area']:
            environment[v]=ex.get_variable_handle(s,v,'Environment')
        if min([*temps.values(),*counts.values(),*occ.values(),*cool.values(),*environment.values()])<0:
            (out/'api_inventory.csv').write_bytes(ex.list_available_api_data_csv(s));raise RuntimeError('Missing handle')
        return True

    def before(s):
        nonlocal last,held,previous,diagnostic
        try:
            if not init(s):return
            if ex.warmup_flag(s) or ex.kind_of_sim(s)!=3:
                for h in [*occ.values(),*cool.values()]:ex.reset_actuator(s,h)
                last=None;return
            ts=pd.Timestamp(year=start.year,month=ex.month(s),day=ex.day_of_month(s))+pd.Timedelta(minutes=ex.hour(s)*60+(ex.zone_time_step_number(s)-1)*5)
            if not start<=ts<end:raise RuntimeError(f'Unexpected time {ts}')
            source_ts=ts-offset
            truth=wide.loc[source_ts].to_numpy(dtype=float)
            observed=wide.loc[source_ts-dt].to_numpy(dtype=float)
            if not np.isfinite(truth).all():raise RuntimeError(f'Missing physical replay {source_ts}')
            temp=np.array([ex.get_variable_value(s,temps[z]) for z in ZONES])
            outdoor=ex.get_variable_value(s,environment['Site Outdoor Air Drybulb Temperature'])
            solar=ex.get_variable_value(s,environment['Site Direct Solar Radiation Rate per Area'])
            if previous is None:previous=temp.copy()
            # At t, previous-bin presence and current air state are available.
            if mpc:
                mpc.state.update(ts-dt,observed,(previous+temp)/2)
                mpc.mass=temp.copy() if mpc.mass is None else mpc.mass+(temp-mpc.mass)/72
                mpc.weather_history[ts]=(outdoor,solar)
            sp=np.full(5,native(ts));active=begin<=ts<end_control
            diagnostic={}
            if active and args.policy=='commission' and native(ts)<25:
                block=int((ts-begin).total_seconds()//1800)
                rng=np.random.default_rng(args.seed+block)
                sp=rng.choice([23.3,23.9,24.5,25.1,25.9,29.4],5)
            elif active and args.policy=='reactive' and native(ts)<25:
                sp=np.where(observed>0,23.9,29.4)
            elif active and args.policy in ('fixed_setback','fixed_precool') and ts.dayofweek<5:
                if args.policy=='fixed_precool' and 12<=ts.hour<14:sp[:]=23.3
                if 14<=ts.hour<18:sp[:]=25.9
            elif active and mpc:
                if ts.minute%15==0:
                    decision_start=time.perf_counter()
                    held,diagnostic=mpc.choose(ts,temp,previous,observed,outdoor,solar)
                    diagnostic['decision_seconds']=time.perf_counter()-decision_start
                sp=held.copy() if native(ts)<25 else np.full(5,native(ts))
            for j,z in enumerate(ZONES):
                ex.set_actuator_value(s,occ[z],float(truth[j]));ex.set_actuator_value(s,cool[z],float(sp[j]))
            last={'local_time':str(ts),'policy':args.policy,'phase':'warmup' if ts<begin else 'control' if ts<end_control else 'recovery',
                  'outdoor_before':outdoor,'solar_before':solar,**diagnostic}
            for j in range(5):
                last.update({f'presence_{j+1}':truth[j],f'observed_{j+1}':observed[j],f'setpoint_{j+1}':sp[j],
                             f'temperature_before_{j+1}':temp[j],f'temperature_previous_{j+1}':previous[j]})
            previous=temp.copy()
        except Exception:
            errors.append(traceback.format_exc());api.runtime.stop_simulation(s)

    def after(s):
        try:
            if errors or last is None or ex.warmup_flag(s) or ex.kind_of_sim(s)!=3:return
            row=last.copy()
            for j,z in enumerate(ZONES,1):
                row[f'temperature_after_{j}']=ex.get_variable_value(s,temps[z])
                row[f'count_{j}']=ex.get_variable_value(s,counts[z])
            completed.append(row)
        except Exception:
            errors.append(traceback.format_exc());api.runtime.stop_simulation(s)

    api.runtime.callback_begin_zone_timestep_before_init_heat_balance(state,before)
    api.runtime.callback_end_zone_timestep_after_zone_reporting(state,after)
    wall=time.monotonic();rc=api.runtime.run_energyplus(state,['-w',str(weather),'-d',str(out),str(building)])
    api.state_manager.delete_state(state)
    pd.DataFrame(completed).to_csv(out/'control_trace.csv',index=False)
    meta={'policy':args.policy,'budget_or_penalty':args.budget,'service_weight':args.service_weight,
        'start':str(start),'control_start':str(begin),'control_end':str(end_control),'end':str(end),
        'return_code':rc,'errors':errors,'steps':len(completed),'expected_steps':int((end-start)/dt),
        'seconds':time.monotonic()-wall,'truth_offset_days':args.truth_offset_days,'seed':args.seed,
        'weather_sha256':hashlib.sha256(weather.read_bytes()).hexdigest(),
        'building_sha256':hashlib.sha256(building.read_bytes()).hexdigest(),
        'weather':'Melbourne IWEC typical year; not observed 2020 weather',
        'comfort':'22--25 C air-temperature band is an experimental surrogate, not ASHRAE-55 compliance',
        'occupancy':'Measured binary presence times assumed design counts [11,5,11,5,20]',
        'scope':'Development experiment in relocated EnergyPlus example; not field validation',
        'final_test_used':False}
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta),flush=True)
    if rc or errors or len(completed)!=meta['expected_steps']:raise RuntimeError('Simulation failed')
    if '0 Severe Errors' not in (out/'eplusout.err').read_text():raise RuntimeError('Severe EnergyPlus error')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True,choices=['recovery_budget','recovery_nomargin','recovery_predictive','native','reactive','commission','fixed_setback','fixed_precool','visit_budget','daily_budget','predictive_mean','predictive_scenario'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--start',default='2020-01-20')
    p.add_argument('--control-start',default='2020-01-27');p.add_argument('--control-end',default='2020-02-10');p.add_argument('--end',default='2020-02-12')
    p.add_argument('--truth-offset-days',type=int,default=0);p.add_argument('--seed',type=int,default=404)
    p.add_argument('--budget',type=float,default=.25);p.add_argument('--service-weight',type=float,default=1)
    p.add_argument('--thermal',type=Path,default=ROOT/'results/thermal_v1/model.json')
    p.add_argument('--forecast',type=Path,default=ROOT/'results/forecast_v1/07/development_predictions_ns.npz')
    p.add_argument('--calibration',type=Path,default=ROOT/'data/recovery_envelope_v2.json')
    args=p.parse_args()
    if pd.Timestamp(args.end)>pd.Timestamp('2020-02-24'):
        raise ValueError('This development driver cannot access the sealed final period')
    simulate(args)
