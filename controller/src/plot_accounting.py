"""Decompose full-period savings into event-associated windows and all remaining time."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from accounting import read
root=Path(__file__).resolve().parents[1]
out=root.parents[1]/'outputs/Controller_Study_20261130/comparison'
group=root/'results/benchmark_v1'
n,m=read(group/'native')
n=n.loc[n.index>=pd.Timestamp(m['control_start'])]
weekday=(n.index.day_of_week<5)&(n.index<pd.Timestamp(m['control_end']))
masks={'Before event (12-14)':weekday&(n.index.hour>=12)&(n.index.hour<14),
       'Event (14-18)':weekday&(n.index.hour>=14)&(n.index.hour<18),
       'Recovery (18-20)':weekday&(n.index.hour>=18)&(n.index.hour<20)}
masks['All remaining time']=~np.logical_or.reduce(list(masks.values()))
policies=[('fixed_precool','Fixed pre-cooling','#b24936'),
          ('predictive_scenario_penalty1_service2','Scenario predictive','#1766a3'),
          ('visit_budget_budget0.25_service2','Episode budget','#00796b')]
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(7.4,3.1));rows=[]
for i,(case,label,color) in enumerate(policies):
    t,_=read(group/case);delta=n.hvac_kwh-t.loc[n.index,'hvac_kwh']
    vals=[float(delta.loc[mask].sum()) for mask in masks.values()]
    np.testing.assert_allclose(sum(vals),delta.sum(),atol=1e-9)
    ax.bar(np.arange(4)+(i-1)*.24,vals,width=.23,label=label,color=color)
    rows.append({'case':case,**dict(zip(masks,vals)),'full_period_kwh':float(delta.sum())})
ax.set_xticks(np.arange(4),masks.keys());ax.set_ylabel('Electricity saving relative to native (kWh)')
ax.axhline(0,c='#444444',lw=.7);ax.grid(axis='y',color='#eeeeee');ax.set_axisbelow(True)
ax.margins(y=.22)
ax.legend(frameon=False,ncol=3,loc='upper center',fontsize=8)
fig.tight_layout()
for ext in ['pdf','svg','png']:fig.savefig(out/f'08_energy_accounting.{ext}',bbox_inches='tight',dpi=220)
pd.DataFrame(rows).to_csv(out/'energy_window_decomposition.csv',index=False)
(out/'energy_window_definition.json').write_text(json.dumps({'pre_event_event_recovery':'Only the ten intervention weekdays',
    'remaining':'Every other interval in the 16-day scored period, including two common-policy recovery days',
    'sum_verified':True},indent=2)+'\n')
