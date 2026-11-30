"""Independent readback, energy accounting and occupied-visit outcomes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from building import ZONES,ELECTRIC_METERS
from control import discomfort,tariff


def read(run):
    run=Path(run);meta=json.loads((run/'run.json').read_text())
    if meta['return_code'] or meta['errors']:raise ValueError('Failed simulation')
    if '0 Severe Errors' not in (run/'eplusout.err').read_text():raise ValueError('Severe engine error')
    t=pd.read_csv(run/'control_trace.csv',parse_dates=['local_time']).set_index('local_time')
    d=pd.read_csv(run/'eplusout.csv')
    split=d['Date/Time'].str.strip().str.split(expand=True)
    d.index=pd.DatetimeIndex(pd.to_datetime('2020/'+split[0],format='%Y/%m/%d')+pd.to_timedelta(split[1])-pd.Timedelta(minutes=5))
    expected=pd.date_range(meta['start'],pd.Timestamp(meta['end'])-pd.Timedelta(minutes=5),freq='5min')
    if not t.index.equals(expected) or not d.index.equals(expected):raise ValueError('Clock/readback mismatch')
    for j,z in enumerate(ZONES,1):
        np.testing.assert_allclose(d[f'{z}:Zone People Occupant Count [](TimeStep)'],t[f'presence_{j}']*[11,5,11,5,20][j-1],atol=1e-8)
        np.testing.assert_allclose(d[f'{z}:Zone Thermostat Cooling Setpoint Temperature [C](TimeStep)'],t[f'setpoint_{j}'],atol=1e-7)
        t[f'temperature_mean_{j}']=d[f'{z}:Zone Mean Air Temperature [C](TimeStep)']
        t[f'exposure_{j}']=t[f'presence_{j}']*discomfort(t[f'temperature_mean_{j}'])/12
        t[f'mrt_{j}']=d[f'{z}:Zone Mean Radiant Temperature [C](TimeStep)']
        for metric,unit in [('PMV',''),('PPD','%')]:
            t[f'{metric.lower()}_{j}']=d[f'{z} PEOPLE 1:Zone Thermal Comfort Fanger Model {metric} [{unit}](TimeStep)']
    t['hvac_kwh']=d[[v+' [J](TimeStep)' for v in ELECTRIC_METERS]].sum(axis=1)/3.6e6
    t['gas_kwh']=d['Heating:NaturalGas [J](TimeStep)']/3.6e6
    t['cost_units']=t.hvac_kwh*np.array([tariff(ts) for ts in t.index])
    if not np.isfinite(t[[f'temperature_mean_{j}' for j in range(1,6)]+['hvac_kwh','gas_kwh']]).all().all():
        raise ValueError('Nonfinite plant output')
    return t,meta


def visits(t):
    episodes=[]
    for room in range(1,6):
        active=None;empty=0;last_occ=None
        for ts,row in t.iterrows():
            if row[f'presence_{room}']>0:
                if active is None:active={'room':room,'arrival':str(ts),'exposure_Kh':0.,'occupied_minutes':0,'left_censored':ts==t.index[0]}
                empty=0;last_occ=ts;active['exposure_Kh']+=row[f'exposure_{room}'];active['occupied_minutes']+=5
            else:empty+=1
            if active is not None and empty>=2:
                active.update(last_occupied=str(last_occ),right_censored=False);episodes.append(active);active=None
        if active is not None:
            active.update(last_occupied=str(last_occ),right_censored=True);episodes.append(active)
    return episodes


def compare(run,baseline):
    t,m=read(run);n,b=read(baseline)
    if not t.index.equals(n.index):raise ValueError('Unpaired clocks')
    warm=t.index<pd.Timestamp(m['control_start'])
    for col in ['hvac_kwh','gas_kwh']+[f'temperature_mean_{i}' for i in range(1,6)]:
        np.testing.assert_allclose(t.loc[warm,col],n.loc[warm,col],atol=1e-8,rtol=1e-9)
    scored=t.loc[t.index>=pd.Timestamp(m['control_start'])];ref=n.loc[scored.index]
    eps=visits(t);eps=[v for v in eps if pd.Timestamp(v['last_occupied'])>=pd.Timestamp(m['control_start'])]
    daily=[]
    for date,g in scored.groupby(scored.index.date):
        base=ref.loc[g.index];hour=g.index.hour
        row={'date':str(date),'hvac_kwh':float(g.hvac_kwh.sum()),'gas_kwh':float(g.gas_kwh.sum()),
             'saving_kwh':float((base.hvac_kwh-g.hvac_kwh).sum()),'cost_saving_units':float((base.cost_units-g.cost_units).sum())}
        for name,mask in [('before_noon',hour<12),('precool',(hour>=12)&(hour<14)),('event',(hour>=14)&(hour<18)),('recovery',(hour>=18)&(hour<20)),('late',hour>=20)]:
            row[name+'_kwh']=float(g.loc[mask,'hvac_kwh'].sum());row[name+'_saving_kwh']=float((base.loc[mask,'hvac_kwh']-g.loc[mask,'hvac_kwh']).sum())
            row[name+'_peak_5min_kw']=float(g.loc[mask,'hvac_kwh'].max()*12) if mask.any() else None
        rec=(hour>=18)&(hour<20)
        row['rebound_peak_delta_5min_kw']=float(((g.loc[rec,'hvac_kwh']-base.loc[rec,'hvac_kwh'])*12).max())
        absolute=g[[f'exposure_{i}' for i in range(1,6)]].sum().to_numpy()
        additional=absolute-base[[f'exposure_{i}' for i in range(1,6)]].sum().to_numpy()
        row['worst_zone_absolute_Kh']=float(absolute.max())
        row['worst_zone_additional_Kh']=float(additional.max())
        for limit in [.1,.25,.5,1.]:row[f'additional_zone_breach_{limit:g}_Kh']=bool(additional.max()>limit+1e-9)
        daily.append(row)
    budget=[.10,.25,.50,1.]
    exposures=np.array([v['exposure_Kh'] for v in eps])
    summary={'policy':m['policy'],'budget_or_penalty':m['budget_or_penalty'],'service_weight':m['service_weight'],
        'hvac_kwh':float(scored.hvac_kwh.sum()),'saving_kwh':float((ref.hvac_kwh-scored.hvac_kwh).sum()),
        'saving_pct':float(100*(ref.hvac_kwh-scored.hvac_kwh).sum()/ref.hvac_kwh.sum()),
        'gas_kwh':float(scored.gas_kwh.sum()),'cost_saving_units':float((ref.cost_units-scored.cost_units).sum()),
        'event_saving_kwh':float(sum(r['event_saving_kwh'] for r in daily if pd.Timestamp(r['date']).dayofweek<5 and pd.Timestamp(r['date'])<pd.Timestamp(m['control_end']))),
        'visits':len(eps),'max_visit_exposure_Kh':float(exposures.max()) if len(eps) else None,
        'visit_breaches':{str(v):int((exposures>v+1e-9).sum()) for v in budget},
        'fallback_decisions':int((scored.get('feasible',pd.Series(dtype=float))==False).sum()),
        'full_forecast_decisions':int((scored.get('forecast_rooms_found',pd.Series(dtype=float))==5).sum()),
        'decision_p95_seconds':float(scored['decision_seconds'].dropna().quantile(.95)) if 'decision_seconds' in scored and scored.decision_seconds.notna().any() else None,
        'final_air_difference_K':float(max(abs(t.iloc[-1][f'temperature_after_{i}']-n.iloc[-1][f'temperature_after_{i}']) for i in range(1,6))),
        'final_mrt_difference_K':float(max(abs(t.iloc[-1][f'mrt_{i}']-n.iloc[-1][f'mrt_{i}']) for i in range(1,6))),
        'interpretation':'Development results only; exposure includes pre-existing native-control discomfort; no safety guarantee'}
    occupied_values=[]
    for i in range(1,6):
        mask=scored[f'presence_{i}']>0
        occupied_values.extend(scored.loc[mask,f'ppd_{i}'].tolist())
    summary['occupied_mean_ppd_assumed_inputs']=float(np.mean(occupied_values)) if occupied_values else None
    Path(run,'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    pd.DataFrame(daily).to_csv(Path(run,'daily_accounting.csv'),index=False)
    pd.DataFrame(eps).to_csv(Path(run,'visit_exposure.csv'),index=False)
    return summary
