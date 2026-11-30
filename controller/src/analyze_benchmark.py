"""Independent full-trace audit, intervention accounting and comparison plots."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from accounting import read,visits
from control import native

LABELS={'native':'Native','reactive':'Reactive','fixed_setback':'Fixed setback',
        'fixed_precool':'Fixed pre-cooling','predictive_mean':'Predictive mean',
        'predictive_scenario':'Predictive scenarios','daily_budget':'Daily budget','visit_budget':'Episode budget'}
COLORS={'native':'#333333','reactive':'#777777','fixed_setback':'#b07b35','fixed_precool':'#b24936',
        'predictive_mean':'#988abb','predictive_scenario':'#5477a5','daily_budget':'#af6b37','visit_budget':'#00796b'}


def rows(group,native_trace):
    status=json.loads((group/'status.json').read_text())
    if status['status'] not in ('completed','completed_with_failures'):raise ValueError('Do not present an incomplete group as finished')
    out=[]
    for item in status['finished']:
        t,m=read(group/item['id']);s=dict(item['summary'])
        np.testing.assert_array_equal(t[[f'presence_{i}' for i in range(1,6)]],native_trace[[f'presence_{i}' for i in range(1,6)]])
        active=(t.index>=pd.Timestamp(m['control_start'])) & (t.index<pd.Timestamp(m['control_end']))
        score=t.index>=pd.Timestamp(m['control_start']);g=t.loc[active];ref=native_trace.loc[score]
        full=t.loc[score]
        warm=~score
        for col in ['hvac_kwh','gas_kwh']+[f'temperature_mean_{i}' for i in range(1,6)]:
            np.testing.assert_allclose(t.loc[warm,col],native_trace.loc[warm,col],atol=1e-8,rtol=1e-9)
        np.testing.assert_allclose(s['hvac_kwh'],full.hvac_kwh.sum(),atol=1e-8)
        np.testing.assert_allclose(s['saving_kwh'],(ref.hvac_kwh-full.hvac_kwh).sum(),atol=1e-8)
        np.testing.assert_allclose(s['saving_pct'],100*s['saving_kwh']/ref.hvac_kwh.sum(),atol=1e-8)
        np.testing.assert_allclose(s['cost_saving_units'],(ref.cost_units-full.cost_units).sum(),atol=1e-8)
        episodes=[v for v in visits(t) if pd.Timestamp(v['last_occupied'])>=pd.Timestamp(m['control_start'])]
        exp=np.array([v['exposure_Kh'] for v in episodes])
        assert len(episodes)==s['visits']
        np.testing.assert_allclose(s['max_visit_exposure_Kh'],exp.max(),atol=1e-8)
        for limit,count in s['visit_breaches'].items():
            assert int((exp>float(limit)+1e-9).sum())==count
        s['total_occupied_exposure_Kh']=float(full[[f'exposure_{i}' for i in range(1,6)]].sum().sum())
        s['censored_episodes']=sum(v['left_censored'] or v['right_censored'] for v in episodes)
        pmv=np.concatenate([full.loc[full[f'presence_{i}']>0,f'pmv_{i}'] for i in range(1,6)])
        s['occupied_mean_absolute_pmv_assumed_inputs']=float(np.mean(np.abs(pmv)))
        s['occupied_fraction_absolute_pmv_above_0_5_assumed_inputs']=float(np.mean(np.abs(pmv)>.5))
        base=np.array([native(ts) for ts in g.index])[:,None]
        sp=g[[f'setpoint_{i}' for i in range(1,6)]].to_numpy();o=g[[f'presence_{i}' for i in range(1,6)]].to_numpy()
        raised=sp>base+.01
        s.update(case=item['id'],forecast=item.get('forecast','neural' if 'predictive' in m['policy'] or 'budget' in m['policy'] else 'none'),
            occupied_setback_zone_hours=float((raised*o).sum()/12),vacant_setback_zone_hours=float((raised*(1-o)).sum()/12),
            precool_zone_hours=float((sp<base-.01).sum()/12),
            gas_saving_kwh=float((ref.gas_kwh-t.loc[score,'gas_kwh']).sum()))
        s['site_energy_saving_kwh']=s['saving_kwh']+s['gas_saving_kwh']
        eligible=g.get('candidates',pd.Series(index=g.index,dtype=float)).fillna(0)>0
        s['eligible_predictive_decisions']=int(eligible.sum())
        s['fallback_fraction']=s['fallback_decisions']/max(1,s['eligible_predictive_decisions'])
        if eligible.any():
            if not (g.loc[eligible,'forecast_rooms_found']==5).all():raise ValueError(f'Missing forecast in {item["id"]}')
        daily=pd.read_csv(group/item['id']/'daily_accounting.csv')
        total=daily[[name+'_kwh' for name in ['before_noon','precool','event','recovery','late']]].sum(axis=1)
        np.testing.assert_allclose(total,daily.hvac_kwh,atol=1e-9)
        for limit in [.1,.25,.5,1.]:
            s[f'additional_zone_breach_days_{limit:g}']=int(daily[f'additional_zone_breach_{limit:g}_Kh'].sum())
        s['worst_day_zone_additional_Kh']=float(daily.worst_zone_additional_Kh.max())
        s['worst_day_zone_absolute_Kh']=float(daily.worst_zone_absolute_Kh.max())
        event=active & (t.index.day_of_week<5)&(t.index.hour>=14)&(t.index.hour<18)
        recovery=active & (t.index.day_of_week<5)&(t.index.hour>=18)&(t.index.hour<20)
        np.testing.assert_allclose(s['event_saving_kwh'],(native_trace.loc[event,'hvac_kwh']-t.loc[event,'hvac_kwh']).sum(),atol=1e-8)
        s['event_peak_5min_kw']=float(t.loc[event,'hvac_kwh'].max()*12)
        s['two_hour_rebound_peak_5min_kw']=float(t.loc[recovery,'hvac_kwh'].max()*12)
        s['two_hour_rebound_excess_peak_kw']=float(((t.loc[recovery,'hvac_kwh']-native_trace.loc[recovery,'hvac_kwh'])*12).max())
        for b,count in s.pop('visit_breaches').items():s[f'visit_breaches_{b}']=count
        out.append(s)
    return out,status


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    n,_=read(args.benchmark/'native')
    primary,status=rows(args.benchmark,n)
    extra=[];astatus=None
    if args.ablations:extra,astatus=rows(args.ablations,n)
    d=pd.DataFrame(primary);allrows=pd.DataFrame(primary+extra)
    allrows.to_csv(args.out/'controller_comparison.csv',index=False)
    # Dominance is evaluated only on the observed grid, without interpolation.
    eligible=d[d.saving_kwh>=0].copy()
    dominated=[]
    for _,r in eligible.iterrows():
        other=eligible[(eligible.event_saving_kwh>=r.event_saving_kwh-1e-9)&
                       (eligible.max_visit_exposure_Kh<=r.max_visit_exposure_Kh+1e-9)&
                       ((eligible.event_saving_kwh>r.event_saving_kwh+1e-9)|
                        (eligible.max_visit_exposure_Kh<r.max_visit_exposure_Kh-1e-9))]
        dominated.append({'case':r['case'],'dominated_on_event_energy_and_episode_exposure':bool(len(other)),
                          'dominating_cases':' | '.join(other['case'])})
    pd.DataFrame(dominated).to_csv(args.out/'observed_grid_dominance.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','legend.fontsize':8})
    fig,axes=plt.subplots(1,2,figsize=(8,3.8),sharey=True)
    for policy,v in d.groupby('policy',sort=False):
        for ax,x in zip(axes,['event_saving_kwh','saving_kwh']):
            ax.scatter(v[x],v.max_visit_exposure_Kh,c=COLORS[policy],label=LABELS[policy],
                       marker='D' if policy=='visit_budget' else 'o',s=28,alpha=.9,edgecolors='white',linewidths=.4)
    axes[0].set(xlabel='Event electricity reduction (kWh)',ylabel='Worst occupied-episode exposure (Kh)')
    axes[1].set_xlabel('Full-period electricity saving (kWh)')
    for ax in axes:
        ax.axhline(.25,color='#777777',lw=.7,linestyle='--');ax.axvline(0,color='#bbbbbb',lw=.6)
        ax.grid(axis='y',color='#eeeeee');ax.set_ylim(bottom=0)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,ncol=4,loc='lower center',bbox_to_anchor=(.5,-.03),frameon=False)
    fig.tight_layout(rect=[0,.12,1,1])
    for ext in ['pdf','svg','png']:fig.savefig(args.out/f'05_controller_tradeoff.{ext}',bbox_inches='tight',dpi=220)
    plt.close(fig)
    if extra:
        selected=d[((d.policy=='visit_budget')&(d.budget_or_penalty==.25)&(d.service_weight==2))|
                   ((d.policy=='predictive_scenario')&(d.budget_or_penalty==1)&(d.service_weight==2))]
        ab=pd.concat([selected,pd.DataFrame(extra)],ignore_index=True)
        ab.to_csv(args.out/'forecast_control_ablation.csv',index=False)
        fig,axes=plt.subplots(1,3,figsize=(9.2,3.5))
        forecast_order=['neural','logistic','calendar','persistence']
        for policy,v in ab.groupby('policy'):
            v=v.set_index('forecast').loc[forecast_order]
            for ax,metric in zip(axes,['event_saving_kwh','max_visit_exposure_Kh','occupied_setback_zone_hours']):
                ax.plot(range(4),v[metric],marker='D' if policy=='visit_budget' else 'o',c=COLORS[policy],label=LABELS[policy],lw=1,ms=4)
        axes[0].set_ylabel('Event electricity reduction (kWh)')
        axes[1].set_ylabel('Worst episode exposure (Kh)')
        axes[1].axhline(.25,c='#777777',ls='--',lw=.7)
        axes[2].set_ylabel('Occupied setback (zone-hours)')
        for ax in axes:
            ax.grid(axis='y',color='#eeeeee');ax.set_xticks(range(4),['Neural','Logistic','Calendar','Persistence'],rotation=28,ha='right')
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.04))
        fig.tight_layout(rect=[0,.08,1,1])
        for ext in ['pdf','svg','png']:fig.savefig(args.out/f'06_forecast_control_ablation.{ext}',bbox_inches='tight',dpi=220)
        plt.close(fig)
    # Fixed illustrative choice: earliest event day with >=60 recorded occupied
    # minutes in the lowest-numbered qualifying room. Never select by savings.
    native_meta=json.loads((args.benchmark/'native/run.json').read_text())
    chosen=None
    for date,g in n.groupby(n.index.normalize()):
        if not pd.Timestamp(native_meta['control_start'])<=date<pd.Timestamp(native_meta['control_end']) or date.dayofweek>=5:continue
        mask=(g.index.hour>=14)&(g.index.hour<18)
        for room in range(1,6):
            if g.loc[mask,f'presence_{room}'].sum()*5>=60:
                chosen=(date,room);break
        if chosen:break
    if chosen:
        date,room=chosen
        sample=n.loc[(n.index>=date)&(n.index<date+pd.Timedelta(days=1))]
        hours=(sample.index-date).total_seconds()/3600
        fig,axes=plt.subplots(4,1,figsize=(7.5,7.2),sharex=True)
        traces=[('native','Native','#555555'),('predictive_scenario_penalty1_service2','Scenario predictive','#1766a3'),
                ('visit_budget_budget0.25_service2','Episode budget','#00796b')]
        for name,label,color in traces:
            t,_=read(args.benchmark/name);t=t.loc[sample.index]
            axes[0].plot(hours,t[f'temperature_mean_{room}'],label=label,c=color,lw=1)
            axes[1].step(hours,t[f'setpoint_{room}'],where='post',c=color,lw=1)
            axes[2].plot(hours,t.hvac_kwh*12,c=color,lw=.85)
            axes[3].plot(hours,(sample.hvac_kwh-t.hvac_kwh).cumsum(),c=color,lw=1.1)
        axes[0].axhspan(22,25,color='#eeeeee',zorder=-3)
        axes[0].set_ylabel('Room air (C)');axes[1].set_ylabel('Cooling setpoint (C)')
        axes[2].set_ylabel('HVAC electricity (kW)');axes[3].set_ylabel('Cumulative saving (kWh)')
        for ax in axes:
            ax.axvspan(14,18,color='#e8d6b3',alpha=.25,zorder=-2)
            ax.fill_between(hours,0,1,where=sample[f'presence_{room}']>0,transform=ax.get_xaxis_transform(),
                color='#528d86',alpha=.10,step='post',zorder=-1)
            ax.grid(axis='y',color='#eeeeee',lw=.5);ax.set_xlim(0,24)
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=3,frameon=False,fontsize=8)
        axes[-1].set(xlabel=f'Local clock hour | {date:%d %B %Y} | Room {room}',xticks=range(0,25,4))
        fig.tight_layout(rect=[0,0,1,.96])
        for ext in ['pdf','svg','png']:fig.savefig(args.out/f'07_occupied_event_trace.{ext}',bbox_inches='tight',dpi=220)
        plt.close(fig)
        (args.out/'illustrative_trace_selection.json').write_text(json.dumps({
            'date':str(date.date()),'room':room,'rule':'Earliest intervention weekday and lowest room ID with at least 60 occupied minutes in 14:00-18:00; no outcome-based selection',
            'scope':'Illustration only; main aggregate comparison uses every date',
            'shading':'Green: recorded room presence. Amber: event window. Grey band: experimental temperature band.'},indent=2)+'\n')
    audit={'primary_status':status['status'],'primary_cases':len(primary),'ablation_cases':len(extra),
           'failed_cases':status['failed']+(astatus['failed'] if astatus else []),'paired_presence_identical':True,
           'energy_window_sum_verified':True,'forecast_lookup_complete_in_predictive_decisions':True,
           'raw_trace_readback_verified':True,'final_test_used':False,
           'summary_energy_cost_and_exposure_recomputed':True,
           'analysis_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'independent_weather_years':0,'typical_weather_years':1,'evaluation_plants':1,
           'claim_scope':'Development comparison, not SOTA, field validation or a statistical safety guarantee'}
    (args.out/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(allrows[['case','saving_pct','event_saving_kwh','max_visit_exposure_Kh','occupied_setback_zone_hours','fallback_fraction']].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--benchmark',type=Path,required=True)
    p.add_argument('--ablations',type=Path);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
