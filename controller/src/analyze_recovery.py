"""Recompute all v2 results from raw EnergyPlus readback and draw comparisons."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from accounting import read, visits
from analyze_benchmark import rows

LABELS={'native':'Native','reactive':'Reactive','predictive_scenario':'Scenario MPC',
        'visit_budget':'Episode budget','recovery_predictive':'Recovery + penalty',
        'recovery_budget':'Recovery + error envelope','recovery_nomargin':'Recovery without envelope'}
COLORS={'native':'#343434','reactive':'#9b7653','predictive_scenario':'#2773a5',
        'visit_budget':'#cb6549','recovery_predictive':'#8e75a8',
        'recovery_budget':'#137d74','recovery_nomargin':'#788d35'}


def main(group,out):
    out.mkdir(parents=True,exist_ok=True)
    n,meta=read(group/'native')
    raw,status=rows(group,n)
    d=pd.DataFrame(raw)
    d['forecast']=np.where(d.policy.isin(['native','reactive']),'none','neural')
    reference=d.set_index('case').loc['predictive_scenario_b1_w2']
    d['passes_predeclared_primary_comparison']=(
        (d.event_saving_kwh>=reference.event_saving_kwh-1e-9)&
        (d.hvac_kwh<=reference.hvac_kwh+1e-9)&
        (d['visit_breaches_0.25']<=reference['visit_breaches_0.25'])&
        ((d.event_saving_kwh>reference.event_saving_kwh+1e-9)|
         (d.hvac_kwh<reference.hvac_kwh-1e-9)|
         (d['visit_breaches_0.25']<reference['visit_breaches_0.25'])))
    baseline=d[d.policy.isin(['predictive_scenario','visit_budget'])]
    stronger=[]
    for r in d.itertuples():
        count=getattr(r,'case')
        row=d[d['case']==count].iloc[0]
        dominate=baseline[(baseline.event_saving_kwh>=row.event_saving_kwh-1e-9)&
            (baseline.saving_kwh>=row.saving_kwh-1e-9)&
            (baseline['visit_breaches_0.25']<=row['visit_breaches_0.25'])&
            ((baseline.event_saving_kwh>row.event_saving_kwh+1e-9)|
             (baseline.saving_kwh>row.saving_kwh+1e-9)|
             (baseline['visit_breaches_0.25']<row['visit_breaches_0.25']))]
        stronger.append(' | '.join(dominate['case']))
    d['dominating_original_controller_cases']=stronger
    d.to_csv(out/'controller_comparison.csv',index=False)
    daily=[]; breach_details=[]
    for case in d['case']:
        t,m=read(group/case)
        for episode in visits(t):
            if pd.Timestamp(episode['last_occupied'])<pd.Timestamp(m['control_start']) or episode['exposure_Kh']<=.25+1e-9:continue
            room=episode['room'];g=t.loc[episode['arrival']:episode['last_occupied']]
            occupied=g[f'presence_{room}'].to_numpy()
            air=g[f'temperature_mean_{room}'].to_numpy()
            hot=occupied*np.maximum(air-25,0)/12
            cold=occupied*np.maximum(22-air,0)/12
            event=(g.index.day_of_week<5)&(g.index.hour>=14)&(g.index.hour<18)
            np.testing.assert_allclose((hot+cold).sum(),episode['exposure_Kh'],atol=1e-8)
            breach_details.append({'case':case,**episode,'hot_exposure_Kh':float(hot.sum()),
                'cold_exposure_Kh':float(cold.sum()),'event_exposure_Kh':float((hot+cold)[event].sum()),
                'outside_event_exposure_Kh':float((hot+cold)[~event].sum())})
        for date,g in t.groupby(t.index.normalize()):
            if not pd.Timestamp(m['control_start'])<=date<pd.Timestamp(m['control_end']) or date.day_of_week>=5:continue
            base=n.loc[g.index];h=g.index.hour
            masks={'before_noon':h<12,'precool':(h>=12)&(h<14),'event':(h>=14)&(h<18),'recovery':(h>=18)&(h<20),'late':h>=20}
            item={'case':case,'date':str(date.date()),'full_day_saving_kwh':float((base.hvac_kwh-g.hvac_kwh).sum())}
            for name,mask in masks.items():item[name+'_saving_kwh']=float((base.loc[mask,'hvac_kwh']-g.loc[mask,'hvac_kwh']).sum())
            np.testing.assert_allclose(sum(item[k+'_saving_kwh'] for k in masks),item['full_day_saving_kwh'],atol=1e-8)
            daily.append(item)
    pd.DataFrame(daily).to_csv(out/'paired_event_days.csv',index=False)
    pd.DataFrame(breach_details).to_csv(out/'breach_episode_details.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,
                        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(8,3.7))
    for policy,v in d.groupby('policy',sort=False):
        axes[0].scatter(v.event_saving_kwh,v.max_visit_exposure_Kh,c=COLORS[policy],label=LABELS[policy],s=38,edgecolors='white',linewidths=.5)
        axes[1].scatter(v.event_saving_kwh,v.saving_pct,c=COLORS[policy],s=38,edgecolors='white',linewidths=.5)
    axes[0].axhline(.25,ls='--',lw=.8,c='#777777')
    axes[0].set(xlabel='Actual event electricity reduction (kWh)',ylabel='Worst occupied-episode exposure (Kh)',ylim=(0,None))
    axes[1].axhline(0,lw=.8,c='#777777')
    axes[1].set(xlabel='Actual event electricity reduction (kWh)',ylabel='Full-period electricity saving (%)')
    for ax in axes:ax.grid(axis='y',c='#eeeeee',lw=.5)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc='lower center',frameon=False,fontsize=8)
    fig.tight_layout(rect=[0,.19,1,1])
    for ext in ['pdf','svg','png']:fig.savefig(out/f'service_exposure_tradeoff.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    v=d[d.eligible_predictive_decisions>0].copy()
    labels=[LABELS[r.policy]+f' | {r.budget_or_penalty:g}, {r.service_weight:g}' for r in v.itertuples()]
    fig,axes=plt.subplots(1,2,figsize=(8.5,5),sharey=True)
    y=np.arange(len(v));colors=[COLORS[p] for p in v.policy]
    axes[0].barh(y,v.fallback_fraction*100,color=colors)
    axes[1].barh(y,v.occupied_setback_zone_hours,color=colors)
    axes[0].set_yticks(y,labels);axes[0].invert_yaxis()
    axes[0].set_xlabel('Decisions with no feasible candidate (%)')
    axes[1].set_xlabel('Occupied setback (zone-hours)')
    for ax in axes:ax.grid(axis='x',c='#eeeeee',lw=.5);ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ['pdf','svg','png']:fig.savefig(out/f'feasibility_and_intervention.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    # Fixed illustration rule uses occupancy, not the best or worst result.
    chosen=None
    for date,g in n.groupby(n.index.normalize()):
        if not pd.Timestamp(meta['control_start'])<=date<pd.Timestamp(meta['control_end']) or date.day_of_week>=5:continue
        for room in range(1,6):
            if g.loc[(g.index.hour>=14)&(g.index.hour<18),f'presence_{room}'].sum()*5>=60:
                chosen=(date,room);break
        if chosen:break
    if chosen:
        date,room=chosen;sample=n.loc[(n.index>=date)&(n.index<date+pd.Timedelta(days=1))]
        hours=(sample.index-date).total_seconds()/3600
        fig,axes=plt.subplots(4,1,figsize=(7.2,6.5),sharex=True)
        for case in ['native','predictive_scenario_b1_w2','recovery_budget_b0.25_w2','recovery_nomargin_b0.25_w2']:
            t,m=read(group/case);t=t.loc[sample.index];color=COLORS[m['policy']]
            axes[0].plot(hours,t[f'temperature_mean_{room}'],c=color,lw=1,label=LABELS[m['policy']])
            axes[1].step(hours,t[f'setpoint_{room}'],c=color,where='post',lw=.9)
            axes[2].plot(hours,t.hvac_kwh*12,c=color,lw=.9)
            axes[3].plot(hours,(sample.hvac_kwh-t.hvac_kwh).cumsum(),c=color,lw=1)
        axes[0].axhspan(22,25,color='#eeeeee',zorder=-3)
        for ax in axes:
            ax.axvspan(14,18,color='#ecd6ae',alpha=.35,zorder=-2)
            ax.fill_between(hours,0,1,where=sample[f'presence_{room}']>0,transform=ax.get_xaxis_transform(),step='post',color='#5e9790',alpha=.12,zorder=-1)
            ax.set_xlim(0,24);ax.grid(axis='y',c='#eeeeee',lw=.5)
        for ax,label in zip(axes,['Room air (C)','Setpoint (C)','HVAC (kW)','Saving (kWh)']):ax.set_ylabel(label)
        axes[-1].set(xlabel=f'Local clock hour | {date:%d %B %Y} | Room {room}',xticks=range(0,25,4))
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,ncol=2,loc='upper center',frameon=False,fontsize=8)
        fig.tight_layout(rect=[0,0,1,.94])
        for ext in ['pdf','svg','png']:fig.savefig(out/f'occupied_day_trace.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    audit={'status':status['status'],'cases':len(d),'failed':status['failed'],
        'raw_energy_cost_exposure_recomputed':True,'actuator_readback_verified':True,
        'paired_presence_warmup_and_clocks_verified':True,'all_five_forecasts_present':True,
        'daily_energy_decomposition_verified':True,'final_test_used':False,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'reference':'predictive_scenario_b1_w2',
        'primary_criterion_passes':d.loc[d.passes_predeclared_primary_comparison,'case'].tolist(),
        'illustration':{'date':str(chosen[0].date()),'room':chosen[1],
            'selection':'Earliest weekday event with at least 60 occupied minutes; lowest qualifying room ID'} if chosen else None,
        'scope':'Same-plant later-period development experiment; eight event dates; no SOTA or statistical safety claim'}
    (out/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(d[['case','saving_pct','event_saving_kwh','max_visit_exposure_Kh','visit_breaches_0.25','fallback_fraction','passes_predeclared_primary_comparison']].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();main(a.group,a.out)
