"""Finite-action scenario predictive control with occupied-visit accounting.

This development implementation has no statistical safety certificate. Uncertainty
comes from recorded occupancy sequences and block-bootstrap thermal models.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

DT_H=1/12
H=36  # one-hour action planning window plus two-hour native recovery tail


def discomfort(temp):
    return np.maximum(22-np.asarray(temp),0)+np.maximum(np.asarray(temp)-25,0)


class ExposureState:
    """A visit ends after two observed vacant bins; midnight never ends a visit."""
    def __init__(self,n=5):
        self.visit=np.zeros(n);self.daily=np.zeros(n);self.empty=np.zeros(n,dtype=int);self.date=None

    def update(self,ts,presence,temperature):
        if self.date != ts.date():self.daily[:]=0;self.date=ts.date()
        o=np.asarray(presence)
        known=np.isfinite(o)
        self.empty=np.where(known & (o==0),self.empty+1,0)
        self.visit=np.where(self.empty>=2,0,self.visit)
        # Unknown presence is conservatively occupied online and cannot reset a visit.
        inc=np.where(known,o,1)*discomfort(temperature)*DT_H
        self.visit+=inc;self.daily+=inc


def weather_path(history,ts,outdoor,solar,horizon):
    """Causal previous-day profile with a decaying current-observation correction."""
    yesterday=history.get(ts-pd.Timedelta(days=1),(outdoor,solar))
    future=[]
    for k in range(horizon):
        past=ts+pd.Timedelta(minutes=5*k)-pd.Timedelta(days=1)
        old=history.get(past,yesterday)
        decay=np.exp(-k/36)
        temp=old[0]+(outdoor-yesterday[0])*decay
        ratio=np.clip((solar+50)/(yesterday[1]+50),.25,2)
        rad=max(0,old[1]*(1+(ratio-1)*decay))
        future.append((temp,rad))
    return np.asarray(future)


def thermal_features(t,last,sp,occ,outdoor,solar,clock,mass=None):
    t=np.asarray(t);shape=t.shape[:-1]
    outdoor=np.broadcast_to(np.asarray(outdoor),shape)
    solar=np.broadcast_to(np.asarray(solar),shape)
    h=clock.hour+clock.minute/60
    active=float(clock.dayofweek<5 and 6<=h<20)
    heating_setpoint=22.2 if active else 16.7
    if mass is None:mass=t
    return np.concatenate([t-24,(t-np.asarray(last))*10,(t-np.asarray(mass)),(outdoor[...,None]-t)/10,
        active*(outdoor[...,None]-t)/10,
        active*(sp-t)/5,active*np.maximum(t-sp,0),np.maximum(heating_setpoint-t,0),
        active*np.maximum(sp-t,0),np.asarray(occ),
        solar[...,None]/1000,solar[...,None]*np.sin(2*np.pi*h/24)/1000,
        solar[...,None]*np.cos(2*np.pi*h/24)/1000,np.full(shape+(1,),np.sin(2*np.pi*h/24)),
        np.full(shape+(1,),np.cos(2*np.pi*h/24)),np.full(shape+(1,),active)],axis=-1)


def native(ts):
    return 23.9 if ts.dayofweek<5 and 6<=ts.hour<20 else 29.4


def tariff(ts):
    # Explicit dimensionless illustrative TOU rates, not a local utility tariff.
    return .30 if ts.dayofweek<5 and 14<=ts.hour<18 else .15


class ScenarioMPC:
    def __init__(self,thermal_path,forecast_path,presence_path,policy,budget,price_weight=1):
        model=json.loads(Path(thermal_path).read_text())
        if not model['validation']['gate_passed']:
            raise ValueError('Thermal validation gate failed; controller experiment is blocked')
        self.coef=np.array(model['coef']);self.intercept=np.array(model['intercept'])
        self.mean=np.array(model['mean']);self.scale=np.array(model['scale'])
        self.policy=policy;self.budget=budget;self.price_weight=price_weight
        self.state=ExposureState();self.mass=None;self.weather_history={}
        fp=np.load(forecast_path)
        if np.max(np.abs(fp['time']))<10**17:
            raise ValueError('Forecast timestamps must be explicit nanoseconds, not pandas-dependent integer units')
        self.pred={(int(t),int(r)):p for t,r,p in zip(fp['time'],fp['room'],fp['p']) if r<=5}
        wide=pd.read_csv(presence_path,index_col=0,parse_dates=True).iloc[:,:5]
        train=wide.loc['2019-10-07':'2019-11-17']
        arr=train.to_numpy(dtype=float);windows=[];times=[];initial=[]
        for i in range(24,len(arr)-H,3):
            if np.isfinite(arr[i:i+H+1]).all():
                windows.append(arr[i+1:i+H+1]);initial.append(arr[i]);times.append(train.index[i])
        self.library=np.asarray(windows);self.initial=np.asarray(initial)
        self.lib_hour=np.array([t.hour+t.minute/60 for t in times])
        self.lib_weekday=np.array([t.dayofweek<5 for t in times])
        if len(self.library)<100:raise ValueError('Insufficient training occupancy sequences')

    def scenarios(self,ts,observed):
        self.forecast_room_coverage=sum((int((ts-pd.Timedelta(minutes=5)).value),r) in self.pred for r in range(1,6))
        probs=np.stack([self.pred.get((int((ts-pd.Timedelta(minutes=5)).value),r),
                      np.repeat(observed[r-1],36)) for r in range(1,6)],axis=1)
        hour=ts.hour+ts.minute/60
        circular=np.minimum(abs(self.lib_hour-hour),24-abs(self.lib_hour-hour))
        dist=np.sum(self.initial!=observed,axis=1)+circular/3+2*(self.lib_weekday!=(ts.dayofweek<5))
        keep=np.argsort(dist,kind='stable')[:256]
        # Preserve within-visit persistence and joint room patterns by selecting
        # whole recorded sequences; independent Bernoulli draws are not used.
        similarity=np.mean((self.library[keep,:36]-probs)**2,axis=(1,2))
        weight=np.exp(-3*dist[keep]-8*similarity);weight/=weight.sum()
        rng=np.random.default_rng(int(ts.value//10**9)%2**32)
        selected=rng.choice(keep,32,replace=True,p=weight)
        occ=self.library[selected]
        if self.policy=='predictive_mean':
            occ=np.repeat(occ.mean(0,keepdims=True),32,axis=0)
        return occ

    def choose(self,ts,temp,last_temp,observed,outdoor,solar):
        native_sp=native(ts)
        if native_sp>25:return np.full(5,native_sp),{'feasible':True,'candidates':0,'predicted_risk':0}
        occ=self.scenarios(ts,np.where(np.isfinite(observed),observed,1))
        forecast_weather=weather_path(self.weather_history,ts,outdoor,solar,H)
        rng=np.random.default_rng(7341)  # same candidate set for all methods/dates
        offsets=np.array([-.6,0,.6,1.2,2.,5.5])
        vectors=[np.zeros(5),np.full(5,-.6),np.full(5,.6),np.full(5,1.2),np.full(5,2.),np.full(5,5.5)]
        vectors.extend(np.eye(5)[j]*v for j in range(5) for v in [.6,1.2,2.,5.5])
        vectors.extend(rng.choice(offsets,size=(16,5)))
        candidates=[(np.asarray(v),duration) for v in vectors for duration in (3,6,12)]
        actions=np.zeros((len(candidates),H,5))
        for j,(v,d) in enumerate(candidates):actions[j,:d]=v
        c=len(candidates);s=len(occ)
        t=np.broadcast_to(temp,(c,s,5)).copy();last=np.broadcast_to(last_temp,(c,s,5)).copy()
        mass=np.broadcast_to(self.mass if self.mass is not None else temp,(c,s,5)).copy()
        visit=np.broadcast_to(self.state.visit,(c,s,5)).copy()
        daily=np.broadcast_to(self.state.daily,(c,s,5)).copy()
        empty=np.broadcast_to(self.state.empty,(c,s,5)).copy()
        peak_visit=visit.copy();cost=np.zeros((c,s));soft=np.zeros((c,s));invalid=np.zeros(c,dtype=bool)
        models=np.arange(s)%len(self.coef)
        first=None
        for k in range(H):
            clock=ts+pd.Timedelta(minutes=5*k)
            base=native(clock);sp=np.clip(base+actions[:,k,:],23.3,29.4)
            if base>25:sp[:]=base
            if first is None:first=sp.copy()
            sp=np.broadcast_to(sp[:,None,:],(c,s,5));o=np.broadcast_to(occ[:,k,:],(c,s,5))
            f=(thermal_features(t,last,sp,o,*forecast_weather[k],clock,mass)-self.mean)/self.scale
            pred=np.einsum('csf,sof->cso',f,self.coef[models])+self.intercept[models][None,:,:]
            # Large predicted excursions indicate an invalid surrogate, not a new optimum.
            invalid |= (np.abs(pred[:,:,:5])>2).any(axis=(1,2)) | ~np.isfinite(pred).all(axis=(1,2))
            next_t=t+np.clip(pred[:,:,:5],-2,2)
            energy=np.maximum(pred[:,:,5],0)
            inc=o*discomfort((t+next_t)/2)*DT_H
            empty=np.where(o<.5,empty+1,0)
            visit=np.where(empty>=2,0,visit)+inc
            peak_visit=np.maximum(peak_visit,visit)
            if k and clock.date()!=(clock-pd.Timedelta(minutes=5)).date():daily[:]=0
            daily+=inc
            cost+=tariff(clock)*energy
            soft+=inc.sum(axis=2)
            # Event-energy term encourages service; full-horizon cost includes recovery.
            if clock.dayofweek<5 and 14<=clock.hour<18:cost+=self.price_weight*energy*.15
            last,t=t,next_t
            mass=mass+(t-mass)/72
        if self.policy=='visit_budget':risk=np.max(peak_visit,axis=2)
        else:risk=np.max(daily,axis=2)
        # Empirical upper-tail mean. This is a development risk score, not a
        # finite-sample guarantee for the real plant or individual occupants.
        tail=np.sort(risk,axis=1)[:,-4:].mean(axis=1)
        objective=cost.mean(axis=1)
        if self.policy in ('predictive_mean','predictive_scenario'):
            objective+=self.budget*soft.mean(axis=1)  # budget argument is penalty weight here
            feasible=np.ones(c,dtype=bool)
        else:feasible=tail<=self.budget+1e-9
        feasible &= ~invalid
        if feasible.any():
            best=np.flatnonzero(feasible)[np.argmin(objective[feasible])]
            command=first[best]
        else:
            best=0;command=np.full(5,native_sp)
        return command,{'feasible':bool(feasible.any()),'candidates':c,
            'predicted_risk':float(tail[best]),'predicted_objective':float(objective[best]),
            'candidate_index':int(best),'invalid_model_candidates':int(invalid.sum()),
            'forecast_rooms_found':int(self.forecast_room_coverage)}
