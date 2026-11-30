"""Optional architecture figure; requires matplotlib (not needed for controller)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
fig,ax=plt.subplots(figsize=(13.6,7.8))
ax.set_xlim(0,1);ax.set_ylim(-.035,1);ax.axis('off')
plt.rcParams['svg.fonttype']='none'
colors={'cpu':'#e9f1f7','rtl':'#f8efdf','plant':'#ebf2eb'}
def box(x,y,w,h,title,body,color,dashed=False):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor='#2b3744',
                          linewidth=1.3,linestyle='--' if dashed else '-'))
    ax.text(x+w/2,y+h-.036,title,ha='center',va='top',fontsize=12,fontweight='bold',color='#172a3b')
    ax.text(x+w/2,y+h-.084,body,ha='center',va='top',fontsize=10.5,linespacing=1.45,color='#243746')
def arrow(a,b):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,color='#2b3744',linewidth=1.4))
ax.text(.5,.95,'RoomGuard hybrid controller',ha='center',fontsize=21,fontweight='bold',color='#172a3b')
ax.text(.5,.902,'Software simulation, fixed-point command supervision and independent evaluation',ha='center',fontsize=11.5,color='#4a5c6b')
box(.04,.61,.26,.19,'Building emulator','Thermal states and HVAC\nWeather and actual occupancy\nElectrical energy',colors['plant'])
box(.37,.61,.26,.19,'Virtual observations','Temperature and presence\nNoise, bias and missing data\nTimestamp and quality',colors['cpu'])
box(.70,.61,.26,.19,'CPU prediction and control','Learned response ensemble\nCausal occupancy forecast\nCandidate pulses and recovery',colors['cpu'])
box(.70,.29,.26,.19,'RTL frame receiver','CRC, sequence and age\nAtomic candidate-frame update\nUnsupported-code rejection',colors['rtl'])
box(.37,.29,.26,.19,'RTL command supervisor','Conservative integer admission\nIndependent clock and timeout\nNative release on fault',colors['rtl'])
box(.04,.29,.26,.19,'Virtual actuator interface','Requested and applied setpoints\nCommand delay, loss and expiry\nExecution readback',colors['cpu'])
arrow((.30,.705),(.37,.705));arrow((.63,.705),(.70,.705))
arrow((.83,.61),(.83,.48));ax.text(.85,.545,'RG01 frame',fontsize=10,va='center')
arrow((.70,.385),(.63,.385));arrow((.37,.385),(.30,.385))
arrow((.17,.48),(.17,.61));ax.text(.145,.545,'Action',fontsize=10,ha='right',va='center')
box(.04,.04,.59,.16,'Independent evaluator','Hidden plant truth and matched native replay\nFull-day energy, occupied exposure and actual intervention',colors['plant'])
box(.70,.04,.26,.16,'Separate RTL predictor kernel','Signed Q4.12 multiply-accumulate\nVerified; outside current loop',colors['rtl'],True)
ax.text(.5,.007,'Current thermal loop uses the integer software reference; RTL is checked by trace replay and separate transport simulation.',
        ha='center',va='top',fontsize=9,color='#4a5c6b')
fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.99)
fig.savefig(ROOT/'architecture.svg',bbox_inches='tight')
fig.savefig(ROOT/'architecture.png',dpi=150,bbox_inches='tight')
plt.close(fig)
