"""One FMI instance per interpreter. Paired branches share initialization and exogenous schedules."""
import sys,os,time,json,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
from fmpy.fmi2 import FMU2Slave
ZONES=('Cor','Eas','Nor','Sou','Wes')
DT=300
def run(day,action,output):
    plant=ROOT/'plant'
    xml=ET.parse(plant/'modelDescription.xml').getroot()
    refs={v.attrib['name']:int(v.attrib['valueReference']) for v in xml.findall('./ModelVariables/ScalarVariable')}
    kpi=json.loads((plant/'resources/kpis.json').read_text())
    temps=[f'hvac_reaZon{z}_TZon_y' for z in ZONES]
    out=temps+['weaSta_reaWeaTDryBul_y','weaSta_reaWeaHGloHor_y']+kpi['ElectricPower']
    coo=[f'hvac_oveZonSup{z}_TZonCooSet' for z in ZONES]
    real=lambda names:[refs[k] for k in names]
    rid=real(out);aid=real([v+'_activate' for v in coo]);uid=real([v+'_u' for v in coo])
    import csv
    sf=plant/'resources/internal_setpoints_occupancy.csv'
    with sf.open() as fp:
        reader=csv.DictReader(fp)
        cols=[f'{key}[{z.lower()}]' for key in ('LowerSetp','UpperSetp','Occupancy') for z in ZONES]
        sch=np.array([[float(r[k]) for k in cols] for r in reader])
    decision=day*86400+12*3600
    begin=decision-48*3600;stop=decision+24*3600
    sim=FMU2Slave(guid=xml.get('guid'),unzipDirectory=str(plant),modelIdentifier='wrapped',instanceName=f'd{day}a{action}')
    sim.instantiate();sim.setupExperiment(startTime=begin,stopTime=stop);sim.enterInitializationMode();sim.exitInitializationMode()
    result=[];state=np.asarray(sim.getReal(rid));t0=time.monotonic()
    for ts in range(begin,stop,DT):
        delta=(ts-decision)/3600
        profile=-1. if action==2 and 0<=delta<2 else 2. if action in [1,2] and 2<=delta<6 else 0.
        row=sch[ts//900]
        on=profile!=0
        sim.setBoolean(aid,[on]*5)
        if on:sim.setReal(uid,(row[5:10]+profile).tolist())
        sim.doStep(ts,DT)
        end=np.asarray(sim.getReal(rid))
        if delta>=-4:
            # endpoint temperature for observable state; trapezoid for interval energy/temperature
            avg=(state+end)*.5
            result.append(np.r_[delta,end[:6]-273.15,end[6],avg[7:].sum()/1000,avg[:5]-273.15,row[:10]-273.15,row[10:]])
        state=end
    sim.terminate();sim.freeInstance()
    r=np.asarray(result)
    if not np.isfinite(r).all():raise ValueError('Invalid simulation output')
    with output.with_suffix('.partial').open('wb') as fp:np.savez_compressed(fp,trajectory=r,day=day,action=action,runtime=time.monotonic()-t0)
    os.replace(output.with_suffix('.partial'),output)
    print(day,action,round(time.monotonic()-t0,1),r.shape,flush=True)
if __name__=='__main__':
    d,a=int(sys.argv[1]),int(sys.argv[2]);p=ROOT/'traces';p.mkdir(exist_ok=True);out=p/f'd{d:03d}_a{a}.npz'
    import fcntl
    with out.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not out.exists():run(d,a,out)
