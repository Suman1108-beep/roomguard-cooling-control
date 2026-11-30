"""Plot the frozen engineering evaluation and prepare a sourced research brief.

Requires matplotlib, numpy, reportlab and Pillow. Does not run or tune a controller.
"""
import csv
import json
import hashlib
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.pagesizes import A4
from PIL import Image as PILImage

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/controller_evaluation'
OUT=ROOT/'research_review'
OUT.mkdir(exist_ok=True)
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.18,'pdf.fonttype':42,'svg.fonttype':'none'})
LABEL={'native':'Native','fixed':'Fixed setback','five_minute':'Five-minute pulse',
       'feedback':'Reactive feedback','mean_model_mpc':'Mean-model MPC',
       'ensemble_float':'Ensemble, float','ensemble_fixed':'Ensemble, integer'}
COLOR={'native':'#555555','fixed':'#c24634','five_minute':'#a97500','feedback':'#818a35',
       'mean_model_mpc':'#1466a3','ensemble_float':'#8d6cab','ensemble_fixed':'#008477'}
SCENARIOS=['ideal','imperfect','stress']
SCEN_LABEL={'ideal':'Ideal inputs','imperfect':'Mild simulated faults','stress':'Stronger simulated faults'}

def rows(path):
    with path.open() as fp:return list(csv.DictReader(fp))

SUMMARY=rows(DATA/'summary.csv'); DAILY=rows(DATA/'daily_results.csv')
META=json.loads((DATA/'evaluation_metadata.json').read_text())

def get(sc,p):return next(r for r in SUMMARY if r['scenario']==sc and r['policy']==p)
def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(FIG/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

def comparisons():
    policies=['five_minute','feedback','mean_model_mpc','ensemble_float','ensemble_fixed']
    fig,axs=plt.subplots(2,3,figsize=(12,6.5),sharey='row')
    y=np.arange(len(policies))
    for j,sc in enumerate(SCENARIOS):
        for i,p in enumerate(policies):
            r=get(sc,p); val=float(r['savings_pct'])
            axs[0,j].errorbar(val,i,xerr=[[val-float(r['ci95_low_pct'])],[float(r['ci95_high_pct'])-val]],
                             fmt='o',color=COLOR[p],capsize=3,markersize=6)
            axs[1,j].barh(i,float(r['applied_zone_minutes_per_day'])/2,
                         color=COLOR[p],height=.6,alpha=.85)
        axs[0,j].set_title(SCEN_LABEL[sc]);axs[0,j].axvline(0,color='#888',lw=.8)
        axs[0,j].set_xlim(-.5,10);axs[0,j].set_xlabel('24 h electricity savings (%)')
        axs[1,j].set_xlim(0,245);axs[1,j].set_xlabel('Applied minutes per zone per day')
        axs[1,j].axvline(5,color='#666',ls=':',lw=1)
    for ax in axs[:,0]:ax.set_yticks(y,[LABEL[p] for p in policies]);ax.invert_yaxis()
    fig.suptitle('Predictive control saves energy in this fixture; the mean-model baseline saves more',fontsize=12,y=1.025)
    fig.text(.5,-.035,'100 paired test seeds per scenario. Error bars: paired bootstrap 95% intervals. All five methods: 0/100 added-exposure breaches per scenario.\nTwo-zone synthetic fixture; no physical FPGA or independent-building validation. Fixed setback is shown in the trade-off figure.',ha='center',fontsize=8)
    fig.tight_layout();save(fig,'01_controller_comparison')

def tradeoff():
    fig,axs=plt.subplots(1,3,figsize=(12,3.7),sharey=True)
    policies=['fixed','five_minute','feedback','mean_model_mpc','ensemble_fixed']
    for ax,sc in zip(axs,SCENARIOS):
        for p in policies:
            rr=[r for r in DAILY if r['scenario']==sc and r['policy']==p]
            ax.scatter([float(r['savings_pct']) for r in rr],[float(r['extra_kh']) for r in rr],
                       c=COLOR[p],s=10,alpha=.42,label=LABEL[p],edgecolors='none')
        ax.axhline(.25,color='#222',ls='--',lw=1)
        ax.set_xlabel('24 h electricity savings (%)');ax.set_title(SCEN_LABEL[sc])
        ax.set_ylim(-.12,4.3);ax.axvline(0,color='#999',lw=.7)
    axs[0].set_ylabel('Worst-zone added occupied exposure (K h)')
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=5,loc='lower center',bbox_to_anchor=(.5,-.07),frameon=False)
    fig.suptitle('Fixed setbacks buy larger savings by exceeding the occupied-exposure limit',fontsize=12,y=1.03)
    fig.text(.5,-.105,'Each point is one simulated day; dashed line is the study-defined 0.25 K h additional-exposure limit.',ha='center',fontsize=8)
    fig.tight_layout();save(fig,'02_energy_exposure_tradeoff')

def trace(sc,seed,p,tag=None):
    path=DATA/'traces'/f'{tag or sc}_{seed}_{p}.csv'
    rr=rows(path)
    return {k:np.array([float(r[k]) for r in rr]) for k in rr[0]}

def timecurves(sc,seed,name,tag=None):
    pp=['native','fixed','mean_model_mpc','ensemble_fixed']
    tt={p:trace(sc,seed,p,tag) for p in pp};h=tt['native']['hour'];end=h+1/12
    fig,axs=plt.subplots(5,1,figsize=(9,10),sharex=True)
    for z in range(2):
        for p,t in tt.items():axs[z].plot(end,t[f'temperature_end_z{z}_c'],color=COLOR[p],lw=1.15,label=LABEL[p])
        occ=tt['native'][f'true_occupancy_z{z}']>0
        axs[z].fill_between(h,22,25,where=occ,step='post',color='#95c79b',alpha=.22)
        axs[z].plot(h,np.where(occ,25,np.nan),color='#2c5632',ls='--',lw=.9)
        axs[z].plot(h,np.where(occ,22,np.nan),color='#2c5632',ls='--',lw=.9)
        axs[z].set_ylabel(f'Zone {z+1}\ntemperature (°C)');axs[z].set_ylim(21.5,29.5)
    for p,t in tt.items():
        axs[2].plot(end,t['power_z0_kw']+t['power_z1_kw'],color=COLOR[p],lw=1,label=LABEL[p])
        axs[3].plot(end,tt['native']['cumulative_energy_kwh']-t['cumulative_energy_kwh'],color=COLOR[p],lw=1.4)
    for z,style in [(0,'-'),(1,'--')]:
        t=tt['ensemble_fixed'];axs[4].step(h,t[f'applied_z{z}_k'],where='post',color=COLOR['ensemble_fixed'],ls=style,lw=1.1,label=f'Ensemble zone {z+1}')
        t=tt['mean_model_mpc'];axs[4].step(h,t[f'applied_z{z}_k'],where='post',color=COLOR['mean_model_mpc'],ls=style,lw=.9,label=f'Mean model zone {z+1}')
    axs[2].set_ylabel('HVAC power\n(kW)');axs[3].set_ylabel('Cumulative saving\nvs native (kWh)')
    axs[4].set_ylabel('Applied setback\n(K)');axs[4].set_xlabel('Simulation hour');axs[4].set_ylim(-.1,2.25)
    axs[4].legend(ncol=2,loc='upper left',fontsize=7,frameon=False)
    for ax in axs:
        ax.axvspan(14,18,color='#747474',alpha=.07);ax.set_xlim(8,24);ax.set_xticks(np.arange(8,25,2))
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc='upper center',bbox_to_anchor=(.52,.964),frameon=False)
    title='First preselected test day' if tag is None else 'Largest ensemble exposure in the stress test'
    fig.suptitle(f'{title} | {SCEN_LABEL[sc]} | seed {seed}',fontsize=12,y=.99)
    fig.subplots_adjust(top=.91,bottom=.12,hspace=.23,left=.12,right=.98)
    fig.text(.12,.025,'Green bands: true occupied periods and the 22–25 °C study band. Grey: 14:00–18:00 request window.\nPower and energy are simulated. Midnight temperatures need not equal the native state; full recovery is not established.',fontsize=8)
    save(fig,name)

def exposuretails():
    fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    for p in ['feedback','mean_model_mpc','ensemble_float','ensemble_fixed']:
        rr=[r for r in DAILY if r['scenario']=='stress' and r['policy']==p]
        x=np.sort([float(r['extra_kh']) for r in rr]);axs[0].step(x,np.arange(1,len(x)+1)/len(x),where='post',color=COLOR[p],label=LABEL[p])
        xx=np.array([float(r['applied_zone_minutes'])/2 for r in rr]);yy=np.array([float(r['savings_pct']) for r in rr])
        axs[1].scatter(xx,yy,s=13,color=COLOR[p],alpha=.45)
    axs[0].axvline(.25,color='#222',ls='--',lw=1);axs[0].set_xlabel('Worst-zone added exposure (K h)');axs[0].set_ylabel('Fraction of simulated days')
    axs[0].set_title('Exposure distribution under stronger faults');axs[0].legend(fontsize=7,frameon=False,loc='lower right')
    axs[1].set_xlabel('Applied minutes per zone per day');axs[1].set_ylabel('24 h electricity savings (%)');axs[1].set_title('Intervention duration versus benefit')
    fig.text(.5,-.035,'The ensemble reduces tail exposure but also saves less. Both predictive methods remain below 0.25 K h in these 100 cases.',ha='center',fontsize=8)
    fig.tight_layout();save(fig,'05_stress_tail_and_duration')

def rtl_waveform():
    path=ROOT/'results/rtl/transport.vcd';lines=path.read_text().splitlines()
    wanted={'#':'Active action','"':'Accepted frame','!':'Frame fault','7':'Watchdog age'}
    values={k:[] for k in wanted};t=0;in_data=False
    for line in lines:
        if line.startswith('$enddefinitions'):in_data=True
        if not in_data or not line:continue
        if line.startswith('#'):t=int(line[1:]);continue
        if line.startswith('b'):
            v,k=line[1:].split()
            if k in wanted and all(c in '01' for c in v):values[k].append((t/3,int(v,2)))
        elif line[0] in '01' and line[1:] in wanted:values[line[1:]].append((t/3,int(line[0])))
    for series in values.values():
        if series:series.append((t/3,series[-1][1]))
    fig,axs=plt.subplots(4,2,figsize=(11,5),sharex='col')
    for i,(k,label) in enumerate(wanted.items()):
        arr=np.array(values[k]);assert len(arr)>0
        for j in range(2):
            axs[i,j].step(arr[:,0],arr[:,1],where='post',color='#1466a3',lw=1.1)
            axs[i,j].set_ylim(-.2,max(1,arr[:,1].max())+.4)
        axs[i,0].set_ylabel(label)
    for ax in axs[:,0]:ax.set_xlim(0,650)
    for ax in axs[:,1]:ax.set_xlim(0,6800)
    axs[0,0].set_title('Packet validation sequence');axs[0,1].set_title('Timeout and recovery sequence')
    for ax in axs[-1]:ax.set_xlabel('Testbench clock cycles (not physical time)')
    fig.suptitle('SystemVerilog transport and watchdog waveforms',fontsize=12,y=1.02)
    fig.text(.5,-.025,'Recorded Icarus simulation. Faults release the active override; validated commands recover it. No physical FPGA measurements.',ha='center',fontsize=8)
    fig.tight_layout();save(fig,'06_rtl_waveforms')

REFERENCES=[
('R1','Zhang et al. (2025). Stochastic occupancy-integrated MPC for multi-objective optimal built environment control. Building Simulation 18, 1963–1999.',
 'https://doi.org/10.1007/s12273-025-1300-4','Published journal article; publisher abstract reviewed.',
 'Stochastic occupancy counts, thermal and CO2 effects, and multi-objective MPC are established prior art.'),
('R2','An et al. (2023). CLUE: Safe Model-Based RL HVAC Control Using Epistemic Uncertainty Estimation. ACM BuildSys.',
 'https://doi.org/10.1145/3600100.3623742','Author-hosted paper and official code reviewed.',
 'Gaussian-process uncertainty and MPPI provide a data-efficient comparator; its paper percentages are not directly comparable to this fixture.'),
('R3','Chee et al. (2024). Uncertainty quantification and robustification of model-based controllers using conformal prediction. L4DC, PMLR 242, 528–540.',
 'https://proceedings.mlr.press/v242/chee24a.html','Published proceedings abstract reviewed.',
 'Calibrated model-error regions and dynamic tightening are established; assumptions must be checked before transferring guarantees.'),
('R4','Drgona, Tuor and Vrabie (2024). Learning Constrained Parametric Differentiable Predictive Control Policies With Guarantees. IEEE Transactions on Systems, Man, and Cybernetics: Systems.',
 'https://drgona.github.io/','Author publication record and PNNL software reviewed.',
 'DPC trains a policy through differentiable dynamics and a control objective; it is an existing method, not a new RoomGuard invention.'),
('R5','Poplawski et al. (2026). A Whole-Building Demonstration of Differentiable Predictive Control with Stochastic Occupant Behavior. SimBuild, 810–821.',
 'https://doi.org/10.26868/30680611.2026.1370','Official proceedings abstract reviewed; full PDF not retrieved.',
 'Occupancy-aware DPC and transfer across zones already have published simulation evidence.'),
('R6','Liu et al. (2026). Decision-focused learning for building HVAC model predictive control: A comparative analysis of grey-box and neural formulations using the BOPTEST framework. Energy.',
 'https://doi.org/10.1016/j.energy.2026.142041','Publisher-indexed introduction/abstract reviewed; full text not retrieved.',
 'Decision-focused training compares grey-box and neural models; low forecast RMSE alone is not a control-performance objective.'),
('R7','Dobbs and Hencey (2014). Model predictive HVAC control with online occupancy model. Energy and Buildings 82, 675–684.',
 'https://doi.org/10.1016/j.enbuild.2014.07.051','Publisher abstract reviewed.',
 'Online occupancy prediction and preconditioning before arrival are long-standing prior art.'),
('R8','Taboga et al. (2026). Building2Building: A Large Scale Benchmark for Generalizable Real-World Reinforcement Learning.',
 'https://arxiv.org/abs/2607.16534','arXiv v1 reviewed; record states to be published at RLC 2026.',
 'EnergyPlus-based generalization tests cover building dynamics and observation/action differences; physical deployment is not implied by the title.'),
('R9','Ruiz de Vargas et al. (2026). Counter-Dyna: Data-Efficient RL-Based HVAC Control using Counterfactual Building Models.',
 'https://arxiv.org/abs/2605.04555','arXiv preprint abstract reviewed; peer-review status not verified.',
 'An emerging model-based RL comparator separates action-sensitive dynamics from exogenous variables.'),
('R10','Barber and Pananjady (2026). Predictive inference for time series: why is split conformal effective despite temporal dependence? ALT, PMLR 313, 1–24.',
 'https://proceedings.mlr.press/v313/barber26a.html','Published proceedings abstract reviewed.',
 'Temporal dependence and predictors with memory complicate direct use of exchangeable-data conformal arguments.'),
('R11','Uncertainty-Aware Adaptive Control for Human-Centric Cyber-Physical Indoor Spaces (2026). CoDIT.',
 'https://doi.org/10.1109/CoDIT70676.2026.11631286','Publisher-indexed abstract reviewed; full text not retrieved.',
 'Occupancy quantiles, conformal calibration, thermal-comfort prediction and risk-averse MPC have already been combined.'),
('R12','PNNL NeuroMANCER; CLUE companion repository; BOPTEST API.',
 'https://github.com/pnnl/neuromancer','Official software documentation reviewed.',
 'Implementation resources: https://github.com/ryeii/CLUE and https://ibpsa.github.io/project1-boptest/docs-userguide/api.html. Pin versions and preserve upstream licences.'),
]

DESIGN='''OCCUPANT-CENTRIC PREDICTIVE CONTROL: RESEARCH DESIGN
Research review date: 22 November 2026
Status: proposed successor design; not implemented or demonstrated by the plots.

DECISION
Retain the mean-model controller as a strong internal baseline. Do not present
the current ensemble or FPGA supervision as a state-of-the-art HVAC controller.
Develop occupancy-belief scenario MPC with calibrated multi-step thermal error
and explicit recovery accounting. Add a learned residual only if it improves
held-out control performance. Evaluate differentiable predictive control later
as an efficiency/transfer comparator, using the same information and actions.

HYPOTHESIS
Conditioning control uncertainty on occupancy transitions and recovery difficulty
can preserve useful savings while reducing occupied-zone tail exposure relative
to a tuned deterministic MPC and a fixed-margin stochastic MPC. The hypothesis
can fail. No first-of-its-kind or state-of-the-art claim is established by this
targeted review. Stochastic occupancy MPC, uncertainty calibration, comfort-aware
control and DPC are all prior art. The research contribution must be a specific,
reproducible improvement in the energy/exposure frontier under held-out shifts.

OCCUPANT-CENTRIC STATE
For each zone maintain a belief about present occupancy, arrival/departure time,
and the uncertainty of that belief. Begin with an explicit hidden-state/Markov
model; compare with schedule-only and oracle-occupancy bounds. Missed PIR-like
observations are not proof of vacancy. Future occupancy is never available to
the deployed controller. Physical heat gains and evaluation use hidden true
occupancy, including unexpected arrivals and extended occupied hours.

Preserve zone-specific temperature bands and distinguish these operational
exposure proxies from measured human comfort. Preference adaptation is a
separate optional module: use actual labelled comfort/preference data if later
available. Simulated preference groups must be labelled as assumptions. Do not
claim personalized comfort, PMV or IAQ validation from temperature-only traces.

PREDICTIVE MODEL
Identify a stable multi-zone RC model with estimated thermal mass states and a
measured-actuation input. Add a small action-conditioned residual or a Gaussian
process only after evaluating the RC baseline. Validate 15, 30, 60 and 120 minute
rollouts, recovery-time errors and plant power, not only one-step temperature.
Keep training, chronological calibration, tuning and final test periods separate.
The independent building plant must not be the learned model used for control.

CONTROL OBJECTIVE AND CONSTRAINTS
Primary task: minimize HVAC electrical energy over a horizon including recovery,
subject to per-zone occupied exposure limits, absolute operating bounds and
equipment constraints. Secondary, separate task: demand-response cost/peak
shifting; report total energy even when the price objective improves.

For true occupancy o_z,t, exposure e_z,t is
  dt * o_z,t * (max(L_z,t - T_z,t, 0) + max(T_z,t - U_z,t, 0)).
This is K h with binary occupancy; person-weighted exposure needs actual counts
and distinct units. Report both absolute exposure and paired additional exposure
relative to native control. Native counterfactuals are evaluation information,
not measurements available to an online controller.

Use scenario forecasts for occupancy, weather, thermal error and actuation.
Optimize expected energy with a constraint on upper-tail cumulative occupied
exposure in every zone (for example, scenario CVaR at a development-chosen level).
Do not replace individual zone limits with a building-wide average. A numerical
scenario constraint is not a distribution-free guarantee of physical comfort.
Use explicit soft-constraint slack when unavoidable, report the slack and
failures, and never hide infeasibility by excluding affected days.

The initial decision interval is five minutes. Select the horizon from thermal
response tests rather than inheriting the current one-hour limit. Use input
move-blocking if necessary to keep CPU solution times below the control period.
All competitors receive identical action bounds, sensors, request windows,
weather forecasts and equipment limits. Use a common action menu first; compare
continuous optimized trajectories in a separate equally enabled experiment.

RECOVERY AND UNCERTAINTY
Calibrate multi-step residuals and arrival prediction intervals by horizon and
occupancy-transition regime on development data. Compare constant margins with
calibrated margins and with no margin. Evaluate conditional coverage and interval
width; serial dependence, policy-induced distribution change and multiple zones
invalidate casual transfers of iid conformal guarantees.

Penalize terminal thermal-state debt and measure realized recovery in continuous
multi-day runs. Evaluate until a predeclared common endpoint; also report residual
thermal-state differences. No saving is established merely by moving energy
beyond midnight. Preserve the original paired daily protocol as a separate audit.

NOVELTY TEST
Candidate mechanism: allocate conservative tightening across zones and prediction
horizons according to calibrated occupancy-transition risk and predicted recovery
time, while respecting a per-zone cumulative exposure cap. Require an ablation
against uniform calibrated tightening; an occupancy-uncertainty method alone is
not novel. Compare the resulting Pareto frontier at matched realized exposure,
not just a single threshold where both controllers have zero breaches. Search
the closest methods in full before making a novelty claim.

REQUIRED BASELINES
Native control; occupancy-triggered thermostat; fixed short/full setback;
schedule-only RC-MPC; observed-occupancy deterministic RC-MPC; stochastic occupancy
MPC with a fixed margin; calibrated stochastic occupancy MPC; a reproducible
CLUE-style or DPC reference with the same action/sensor boundary. Code availability
does not mean cross-plant integration is already solved. Separate tuning budget,
model training data and run-time constraints from controller architecture.

REQUIRED ABLATIONS
Schedule-only versus sensed/predicted occupancy; exact occupancy oracle as a
nondeployable upper-information bound; RC versus residual model; one-step versus
multi-step/decision-focused training; fixed versus calibrated tightening;
with/without terminal recovery; uniform versus zone-specific risk treatment;
float versus quantized inference. Use separate controlled changes, not an
uninterpretable collection of new components.

EVALUATION
Existing Chicago and Denver BOPTEST archives are development data. A first
independent control experiment must use chronological periods not already used
to choose this design. Add an independent multi-zone EnergyPlus/BOPTEST case and
weather shifts. Verify that each chosen emulator exposes the required occupancy
and actuation inputs. Any modified occupancy schedule must change physical gains;
changing the scoring mask or occupancy observation alone is not an occupancy shift.

Report total HVAC kWh, cost and peak separately; absolute/added occupied exposure;
worst-zone and tail exposure; unexpected-arrival recovery time; executed duration;
sensor-age/fallback behaviour; invalid command rates; prediction calibration;
and CPU solve time. Resample independent weeks/scenario seeds, not correlated
five-minute points, for confidence intervals. Include all test days and failures.
Repeated fault versions of one underlying day are paired, not independent days.

SUCCESS / STOP RULES
Freeze practically meaningful benefit and non-inferiority tolerances before
testing. At matched occupied exposure, seek a paired improvement over the tuned
deterministic baseline across multiple buildings and occupancy regimes. Alternatively
show lower tail exposure at comparable energy with an explicit acceptable cost.
If no component improves the held-out frontier, remove it. Do not tighten the
exposure threshold after seeing these results merely to make the ensemble win.

IMPLEMENTATION ORDER
1. Reproduce a tuned deterministic RC-MPC on an independent plant and audit the
   occupancy/action interface. This is the gate before further architecture work.
2. Add occupancy beliefs and held-out arrival/false-vacancy experiments.
3. Add calibrated scenario constraints and recovery, one ablation at a time.
4. Compare decision-focused training or DPC only when the control task is stable.
5. Freeze evaluation, run cross-building tests and inspect failures.
6. Consider policy compression or FPGA deployment only after the controller
   demonstrates useful behaviour. Retain the RTL command supervisor as a separate
   reliability component; compare with a microcontroller implementation.

COMPUTE
The RC estimator, small residual and initial scenario MPC are intended for CPU
development. Profile independent-emulator wall time and solver latency before
estimating the full experiment. An A100 can accelerate batched neural policy
training; it cannot substitute for independent plant validation. No expensive
hardware or MATLAB licence is needed to start this design.
'''

def report():
    (OUT/'RESEARCH_DESIGN.txt').write_text(DESIGN)
    refs=[dict(id=i,citation=c,url=u,review_status=s,relevance=r) for i,c,u,s,r in REFERENCES]
    (OUT/'references.json').write_text(json.dumps(refs,indent=2,ensure_ascii=False)+'\n')
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='BodyR',fontName='Helvetica',fontSize=10,leading=14,spaceAfter=9,textColor=colors.HexColor('#253340')))
    styles.add(ParagraphStyle(name='SmallR',fontName='Helvetica',fontSize=8.3,leading=11,spaceAfter=6))
    styles.add(ParagraphStyle(name='HeadR',fontName='Helvetica-Bold',fontSize=17,leading=21,spaceAfter=14,textColor=colors.HexColor('#123a57')))
    styles.add(ParagraphStyle(name='SubR',fontName='Helvetica-Bold',fontSize=11,leading=14,spaceBefore=8,spaceAfter=6))
    story=[]
    def para(text,style='BodyR'):story.append(Paragraph(text,styles[style]))
    def heading(text):para(text,'HeadR')
    def fig(name,width=495,maxheight=505):
        path=FIG/f'{name}.png';w,h=PILImage.open(path).size
        scale=min(width/w,maxheight/h);story.append(Image(str(path),w*scale,h*scale));story.append(Spacer(1,8))
    def table(data,widths):
        converted=[[Paragraph(str(c),styles['SmallR']) for c in row] for row in data]
        tab=Table(converted,colWidths=widths,hAlign='LEFT',repeatRows=1)
        tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8f0f6')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#56768b')),
            ('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d4dce2')),('LEFTPADDING',(0,0),(-1,-1),7),
            ('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.append(tab);story.append(Spacer(1,10))
    heading('Occupant-Centric Predictive Cooling')
    para('Controller evidence and research design | 22 November 2026','SubR')
    para('<b>Recommendation.</b> Develop occupancy-belief scenario MPC with calibrated multi-step uncertainty and explicit recovery accounting. Keep a tuned deterministic MPC as the primary baseline. Treat differentiable predictive control as a later comparison or efficient policy implementation.')
    para('This brief separates completed synthetic-fixture results from the proposed successor controller. The current implementation is an engineering prototype. It is not a demonstrated state-of-the-art controller, a physical FPGA result, or an independent building benchmark.')
    para('What the expanded experiment establishes','SubR')
    para('The frozen model and controller were evaluated on 100 fresh seeds under each of three input/fault conditions: 2,100 daily trajectories across seven policies. The same underlying seeds are reused across conditions. All 56 earlier trajectories were replayed and their totals reproduced after adding time-series logging.')
    data=[['Condition','Mean-model MPC<br/>saving / breaches','Integer ensemble<br/>saving / breaches']]
    for sc in SCENARIOS:
        a,b=get(sc,'mean_model_mpc'),get(sc,'ensemble_fixed')
        data.append([SCEN_LABEL[sc],f"{float(a['savings_pct']):.2f}% / {a['breaches']}/100",f"{float(b['savings_pct']):.2f}% / {b['breaches']}/100"])
    table(data,[165,165,165])
    para('The mean-model controller saves more in every condition. Under stronger faults, worst observed added exposure is 0.206 K h for the mean-model controller and 0.096 K h for the integer ensemble. Both remain below the existing 0.25 K h limit. This supports an energy/exposure trade-off, not overall superiority of the ensemble.')
    para('Scope and limitations','SubR')
    para('The plant is a two-zone synthetic fixture. Occupancy and comfort bands are simulated; there is no human preference dataset or subjective comfort validation. The observation faults are engineering assumptions. The 24 h energy boundary does not demonstrate equal terminal thermal states or complete recovery. The FPGA modules are tested separately from the thermal simulation.')
    story.append(PageBreak());heading('1. Savings and actual intervention')
    fig('01_controller_comparison',maxheight=395)
    para('The predictive methods maintain meaningful intervention durations in this fixture; their savings do not arise solely from an almost immediate return to native control. This does not establish an advantage of the ensemble over the simpler predictor. The plotted uncertainty intervals describe variability within this fixture distribution only.')
    para('Each point is the ratio of aggregate saved electricity to aggregate native electricity. Bootstrap intervals use 2,000 paired seed resamples. Applied minutes are total zone-minutes divided by two. They do not indicate equal timing or duration in each zone. The fixed full setback is excluded from this panel because it breaches on 100/100 ideal and mild-fault days and 98/100 stronger-fault days.','SmallR')
    fig('05_stress_tail_and_duration',maxheight=195)
    story.append(PageBreak());heading('2. Energy versus occupied exposure')
    fig('02_energy_exposure_tradeoff',maxheight=260)
    para('Large fixed setbacks produce larger apparent energy savings but impose substantial occupied-temperature exposure. The learning comparison should therefore use matched realized exposure or a full trade-off curve, not energy savings alone.')
    para('Why an occupant-centric redesign is needed','SubR')
    para('The present controller protects scheduled occupied hours even when sensed presence is negative. That is conservative, but it can mask the value of real occupancy information. A schedule-only ablation has not yet been run. The new experiment must compare scheduled, sensed/predicted and oracle occupancy while leaving the physical occupancy and scoring truth unchanged.')
    para('An occupancy-aware controller is one valid form of occupant-centric control. Personal comfort preference and occupant feedback are additional dimensions. The proposed work should protect each occupied zone and handle unexpected arrivals first, while describing any temperature-band metric as an operational proxy for comfort. It should not claim preference learning from synthetic labels.')
    para('Energy accounting','SubR')
    para('Residual thermal mass differences persist at midnight in these runs. Continuous multi-day tests and measured recovery are required before treating the percentages as transferable savings. The new design must also separate an electricity-saving objective from a price-shifting or peak-reduction objective: success on one does not imply success on the others.')
    story.append(PageBreak());heading('3. A preselected daily trajectory')
    fig('03_ideal_time_curves',maxheight=610)
    para('Seed 91000 was selected before the expanded evaluation. No median or best-performing day was selected after inspecting the results. The figure displays 08:00-24:00; cumulative energy includes the full midnight-to-midnight trajectory.','SmallR')
    story.append(PageBreak());heading('4. The largest observed ensemble exposure')
    fig('04_stress_time_curves',maxheight=610)
    para(f"The stress example is seed {META['selected_worst_stress_seed']}, selected by the largest ensemble additional exposure, not by its savings. It is an explicitly selected failure-oriented diagnostic, not a representative-day estimate.",'SmallR')
    story.append(PageBreak());heading('5. Methods worth reproducing')
    table([
        ['Approach','Evidence and role','What it does not establish'],
        ['Stochastic occupancy MPC [R1, R7]','Forecast occupancy distributions and incorporate physical heat gains; use as the occupant-centric foundation.','Occupancy prediction plus MPC is already established.'],
        ['GP model-based control / CLUE [R2]','Use uncertainty-aware action rollouts as a learning-based comparator. Official code is available.','Its published savings cannot be compared numerically with a different plant and baseline.'],
        ['Conformal robustification [R3, R10]','Replace an arbitrary fixed margin with calibrated multi-step error regions; audit conditional coverage.','Ordinary exchangeable-data coverage is not automatically a closed-loop, joint comfort guarantee.'],
        ['Decision-focused learning [R6]','Train the model against control consequences and compare with prediction-error training.','A neural model or lower RMSE does not automatically improve control.'],
        ['Differentiable predictive control [R4, R5]','Train a compact policy through a differentiable plant model; examine CPU latency and cross-zone transfer.','DPC and occupancy-aware DPC are prior art, and deployment needs independent validation.'],
        ['Broader model-based RL / transfer [R8, R9]','Use broader plant variation and an emerging model-based RL comparison once the core task is stable.','These are not prerequisites for the first defensible controller.']
    ],[113,205,177])
    para('The recommendation is a staged design, not an instruction to combine every method. Start with a strong RC-MPC implementation and test one addition at a time. The current seven-action, one-hour predictor is an internal baseline; it is not a reproduction of the stronger published methods above.')
    para('A close 2026 CoDIT paper already combines occupancy quantiles, conformal calibration, comfort prediction and risk-averse MPC [R11]. Therefore, that bundle alone cannot be presented as the new contribution. Full-text comparison with the closest methods remains a prerequisite for a novelty claim.')
    story.append(PageBreak());heading('6. Proposed controller and contribution test')
    for title,body in [
        ('Occupancy belief','Maintain zone-level beliefs about presence and arrival/departure timing from causal observations. Include missed detections and unexpected arrivals; do not equate a missing sensor report with vacancy.'),
        ('Thermal state and recovery','Estimate thermal mass states with a fitted RC model. Add a small learned residual only if it improves held-out multi-step control. Include HVAC lag, actuation limits and the energy required to recover comfort.'),
        ('Scenario optimization','Optimize cooling trajectories over occupancy, weather and model-error scenarios. Constrain cumulative exposure per zone and examine upper-tail exposure. Penalize or constrain terminal thermal-state debt. Report infeasibility and slack.'),
        ('Adaptive uncertainty treatment','Compare uniform fixed margins, uniform calibrated margins and occupancy-transition/recovery-conditioned tightening. Calibration uses development data; test results must not tune the margin or redefine success.'),
        ('Candidate contribution','Test whether occupancy-transition and recovery-conditioned tightening improves the held-out energy/exposure frontier over both deterministic and fixed-margin stochastic MPC, while preventing repeated exposure in the same zone. This is a hypothesis, not a verified novelty claim.'),
        ('Later embedded implementation','After useful control is established, compare a compact DPC policy or quantized predictor with the CPU baseline. Keep the Verilog command supervisor for protocol checks and predictable fallback. Measure its value against a microcontroller implementation.')]:
        para(title,'SubR');para(body)
    story.append(PageBreak());heading('7. Evidence required before a strong claim')
    table([
        ['Experiment','Required comparison / reporting'],
        ['Independent closed-loop control','Fresh chronological periods in the Chicago/Denver emulators plus another plant or climate. Verify input and occupancy interfaces. Test continuous multi-day operation and recovery.'],
        ['Occupancy value','Schedule-only vs sensed/predicted occupancy vs oracle. Change true occupancy and physical gains for early arrivals, late stays and irregular meetings; score with hidden truth.'],
        ['Strong baselines','Tuned deterministic RC-MPC, stochastic occupancy MPC, fixed/short setbacks and a reproducible published learning-based controller. Match action space, forecasts, sensors and tuning budget.'],
        ['Mechanism ablations','RC/residual, fixed/calibrated margin, with/without recovery, uniform/zone-specific treatment and prediction/decision-focused training.'],
        ['Outcome metrics','HVAC kWh, cost and peak separately; absolute/additional occupied exposure; worst zone and tail exposure; arrival recovery time; executed duration; calibration and CPU solve time.'],
        ['Statistical design','Use paired independent weeks/seeds and report all failures. Freeze practical benefit and non-inferiority tolerances before evaluation. Do not treat five-minute samples as independent repetitions.'],
        ['Stop rule','Remove additions that do not improve the held-out frontier. A null result or a simpler winner must remain visible.']
    ],[120,375])
    para('What can run without the A100','SubR')
    para('RC identification, occupancy models, initial scenario MPC and test orchestration can be developed on the CPU. Profile the independent simulator and solver before estimating the full run time. GPU acceleration becomes useful for larger neural-policy training and broad sweeps; it is not the gate for a rigorous first comparison.')
    story.append(PageBreak());heading('8. Digital verification is separate evidence')
    fig('06_rtl_waveforms',maxheight=310)
    para('These are recorded SystemVerilog simulation waveforms from the existing transport/watchdog test. They demonstrate command acceptance, fault release and timeout behaviour in the digital design. They do not measure FPGA hardware latency, board power, building comfort or energy savings.')
    para('Reproducibility','SubR')
    para('The package includes the frozen model, daily result tables, selected interval traces, source hashes, the evaluation protocol and graph-generation code. Re-run tools/evaluate_controller.py to reproduce the expanded fixture experiment. Run tools/research_review.py in an environment with NumPy, Matplotlib, ReportLab and Pillow to regenerate this brief and all vector plots.')
    para('The successor controller described in Sections 6-7 has not been implemented. These plots belong to the existing prototype and must not be attributed to the proposed design.')
    for page_refs in [REFERENCES[:6],REFERENCES[6:]]:
        story.append(PageBreak());heading('References and review scope')
        for i,c,u,s,r in page_refs:
            para(f'<b>[{i}] {escape(c)}</b>','SmallR')
            para(f'<link href="{escape(u)}" color="#1466a3">{escape(u)}</link><br/>{escape(s)}<br/>{escape(r)}','SmallR')
            story.append(Spacer(1,5))
        para('Targeted research review, not a systematic review. Publication and preprint status are distinguished where verified. Reported literature percentages use different plants, baselines and boundaries and are not used as direct rankings against RoomGuard.','SmallR')
    path=OUT/'RoomGuard_Controller_Evidence_and_Research_Design.pdf'
    doc=SimpleDocTemplate(str(path),pagesize=A4,rightMargin=50,leftMargin=50,topMargin=44,bottomMargin=44,
                         title='Occupant-Centric Predictive Cooling: Evidence and Research Design',author='RoomGuard Research')
    def page(c,d):
        c.saveState();c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#657581'))
        c.drawString(50,25,'RoomGuard | Controller evidence and research design | 22 November 2026')
        c.drawRightString(A4[0]-50,25,str(d.page));c.restoreState()
    doc.build(story,onFirstPage=page,onLaterPages=page)
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [DATA/'summary.csv',DATA/'daily_results.csv',DATA/'protocol.json',Path(__file__)]}
    (OUT/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(path)

if __name__=='__main__':
    comparisons();tradeoff()
    timecurves('ideal',91000,'03_ideal_time_curves')
    timecurves('stress',META['selected_worst_stress_seed'],'04_stress_time_curves','stress_worst')
    exposuretails();rtl_waveform();report()
