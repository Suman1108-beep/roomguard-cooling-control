"""Vector scientific figures from saved, verified development artifacts."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from accounting import read


def save(fig,out,name):
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',dpi=220)
    plt.close(fig)


def plot(root,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.titlesize':10,
        'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.linewidth':.7,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8})
    d=pd.read_csv(root/'results/forecast_v1/forecast_comparison.csv',dtype={'study':str})
    fig,axes=plt.subplots(1,3,figsize=(8.2,2.8),sharex=True)
    methods=[('neural_ensemble','Neural ensemble','#00796b','o','-'),('logistic','Logistic','#1766a3','s','-'),
             ('calendar','Weekly calendar','#b66b20','^','--'),('persistence','Persistence','#666666','x',':')]
    for ax,study in zip(axes,['07','10','30']):
        for key,label,color,marker,style in methods:
            v=d[(d.study==study)&(d.method==key)].sort_values('horizon_minutes')
            ax.plot(v.horizon_minutes,v.brier,label=label,color=color,marker=marker,linestyle=style,lw=1.3,ms=3)
        ax.set(title=f'Study {study}',xlabel='Forecast horizon (min)',ylim=(0,None))
        ax.grid(axis='y',color='#dddddd',lw=.5);ax.set_xticks([15,60,120,180])
    axes[0].set_ylabel('Brier score (lower is better)')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.5,-.03),frameon=False)
    fig.tight_layout(rect=[0,.07,1,1]);save(fig,out,'01_forecast_development')

    fig,ax=plt.subplots(figsize=(5.6,3.1))
    for folder,label,color,style in [('thermal_v1','Initial surrogate; development actions','#999999','--'),
        ('thermal_alpha_100','Selected surrogate; development actions','#1766a3','-'),
        ('thermal_seed606','Frozen surrogate; new action seed','#00796b','-')]:
        fname='rollouts.csv' if folder=='thermal_seed606' else 'rollout_validation.csv'
        v=pd.read_csv(root/'results'/folder/fname)
        q=v.groupby('step').max_error_K.quantile(.95)
        ax.plot(q.index*5,q.values,label=label,color=color,linestyle=style,lw=1.3)
    ax.set(xlabel='Free-running horizon (min)',ylabel='95th percentile worst-zone error (K)',ylim=(0,None))
    ax.grid(axis='y',color='#dddddd',lw=.5);ax.legend(frameon=False,loc='upper left')
    fig.tight_layout();save(fig,out,'02_thermal_rollouts')

    t,_=read(root/'results/visit_budget_smoke');n,_=read(root/'results/native_pair_smoke')
    start=pd.Timestamp('2020-01-29');end=pd.Timestamp('2020-02-01')
    t=t.loc[(t.index>=start)&(t.index<end)];n=n.loc[t.index]
    hours=(t.index-start).total_seconds()/3600
    fig,axes=plt.subplots(3,1,figsize=(7.4,6),sharex=True,gridspec_kw={'height_ratios':[1.3,1,1]})
    axes[0].axhspan(22,25,color='#eeeeee',zorder=0,label='Experimental temperature band')
    axes[0].plot(hours,n.temperature_mean_1,color='#777777',lw=1,label='Native control')
    axes[0].plot(hours,t.temperature_mean_1,color='#00796b',lw=1.2,label='Visit-budget control')
    axes[0].fill_between(hours,0,1,where=t.presence_1.to_numpy()>0,transform=axes[0].get_xaxis_transform(),color='#d4a72c',alpha=.14,label='Recorded presence, room 1')
    axes[0].set_ylabel('Room 1 air temperature (°C)');axes[0].set_ylim(20,29)
    axes[0].legend(ncol=2,frameon=False,loc='upper left',fontsize=7)
    axes[1].plot(hours,n.hvac_kwh*12,color='#777777',lw=.8,label='Native control')
    axes[1].plot(hours,t.hvac_kwh*12,color='#00796b',lw=.9,label='Visit-budget control')
    axes[1].set_ylabel('HVAC electricity\n5-min average power (kW)')
    axes[2].plot(hours,(n.hvac_kwh-t.hvac_kwh).cumsum(),color='#00796b',lw=1.3)
    axes[2].axhline(0,color='#777777',lw=.6);axes[2].set_ylabel('Cumulative electricity\nsaving (kWh)');axes[2].set_xlabel('Hours from 29 January 2020, 00:00')
    for ax in axes:
        ax.axvspan(14,18,color='#1766a3',alpha=.08)
        ax.axvline(24,color='#333333',linestyle=':',lw=.8)
        ax.set_xlim(0,72);ax.set_xticks(np.arange(0,73,12));ax.grid(axis='y',color='#dddddd',lw=.5)
    axes[2].text(25,.05,'Common recovery',transform=axes[2].get_xaxis_transform(),fontsize=8)
    fig.tight_layout();save(fig,out,'03_controller_smoke_trace')

    model=json.loads((root/'data/building/5ZoneAirCooled.epJSON').read_text())
    fig,ax=plt.subplots(figsize=(7,4))
    for name,surface in model['BuildingSurface:Detailed'].items():
        if surface['surface_type']!='Floor' or not surface['zone_name'].startswith('SPACE'):continue
        vertices=np.array([[v['vertex_x_coordinate'],v['vertex_y_coordinate']] for v in surface['vertices']])
        ax.add_patch(Polygon(vertices,facecolor='#f5f6f7',edgecolor='#333333',lw=1))
        x,y=vertices.mean(0);zone=surface['zone_name']
        ax.text(x,y+.6,zone,ha='center',va='center',fontsize=8)
        ax.scatter([x-.45],[y-.3],marker='s',c='#1766a3',s=18)
        ax.scatter([x+.45],[y-.3],marker='^',c='#a24f2a',s=22)
    ax.scatter([],[],marker='s',c='#1766a3',s=18,label='Simulated temperature observation')
    ax.scatter([],[],marker='^',c='#a24f2a',s=22,label='Cooling setpoint command')
    ax.set(xlim=(-1,31.5),ylim=(-1,16.2),xlabel='Model x-coordinate (m)',ylabel='Model y-coordinate (m)',aspect='equal')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2,frameon=False,fontsize=8)
    fig.tight_layout();save(fig,out,'04_evaluation_plant_geometry')
    captions={
        '01_forecast_development':'Chronological development performance. The source studies, missing-data exclusions and small number of independent weeks limit generalization. Final test periods are not shown.',
        '02_thermal_rollouts':'Empirical 95th percentile of worst-zone absolute temperature error at each free-running horizon. Lines compare the initial model, selected model and frozen selected model under a new commissioning action seed. These are error distributions, not confidence or safety bounds.',
        '03_controller_smoke_trace':'One intervention day followed by two common-policy recovery days. Room 1 was selected by numeric ID. The figure is an interface and mechanism example, not the final comparative result. Electricity savings exclude gas; measured presence scales assumed design head counts. The intervention day was vacant in all five rooms; occupied recovery days do not establish comfort protection during intervention.',
        '04_evaluation_plant_geometry':'Floor polygons taken directly from the EnergyPlus model coordinates. Symbols denote virtual observations and commands; they do not indicate installed hardware or the layout of the recorded-occupancy building.'}
    (out/'captions.json').write_text(json.dumps(captions,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();plot(a.root,a.out)
