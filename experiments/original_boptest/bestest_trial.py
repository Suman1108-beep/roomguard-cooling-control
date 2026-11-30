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
    plant=ROOT/'bestest_plant'
    xml=ET.parse(plant/'modelDescription.xml').getroot()
    refs={v.attrib['name']:int(v.attrib['valueReference']) for v in xml.findall('./ModelVariables/ScalarVariable')}
    kpi=json.loads((plant/'resources/kpis.json').read_text())
    temps=['zon_reaTRooAir_y']
    out=temps+['zon_weaSta_reaWeaTDryBul_y','zon_weaSta_reaWeaHGloHor_y']+kpi['ElectricPower']+kpi['GasPower']
    coo=['con_oveTSetCoo']
    real=lambda names:[refs[k] for k in names]
    rid=real(out);aid=real([v+'_activate' for v in coo]);uid=real([v+'_u' for v in coo])
    import csv
    sf=plant/'resources/internal_setpoints_occupancy.csv'
    with sf.open() as fp:
        reader=csv.DictReader(fp)
        cols=[f'{key}[1]' for key in ('LowerSetp','UpperSetp','Occupancy')]
        values=np.array([[float(r['time'])]+[float(r[k]) for k in cols] for r in reader]); times=values[:,0];sch=values[:,1:]
    decision=day*86400+12*3600
    begin=decision-48*3600;stop=decision+24*3600
    sim=FMU2Slave(guid=xml.get('guid'),unzipDirectory=str(plant),modelIdentifier='wrapped',instanceName=f'd{day}a{action}')
    sim.instantiate();sim.setupExperiment(startTime=begin,stopTime=stop);sim.enterInitializationMode();sim.exitInitializationMode()
    result=[];state=np.asarray(sim.getReal(rid));t0=time.monotonic()
    for ts in range(begin,stop,DT):
        delta=(ts-decision)/3600
        profile=-1. if action==2 and 0<=delta<2 else 2. if action in [1,2] and 2<=delta<6 else 0.
        row=sch[np.searchsorted(times,ts,side='right')-1]
        on=profile!=0
        sim.setBoolean(aid,[on])
        if on:sim.setReal(uid,[row[1]+profile])
        sim.doStep(ts,DT)
        end=np.asarray(sim.getReal(rid))
        if delta>=-4:
            # endpoint temperature for observable state; trapezoid for interval energy/temperature
            avg=(state+end)*.5
            result.append(np.r_[delta,end[:2]-273.15,end[2],avg[3:-1].sum()/1000,avg[-1]/1000,avg[0]-273.15,row[:2]-273.15,row[2]])
        state=end
    sim.terminate();sim.freeInstance()
    r=np.asarray(result)
    if not np.isfinite(r).all():raise ValueError('Invalid simulation output')
    with output.with_suffix('.partial').open('wb') as fp:np.savez_compressed(fp,trajectory=r,day=day,action=action,runtime=time.monotonic()-t0)
    os.replace(output.with_suffix('.partial'),output)
    print(day,action,round(time.monotonic()-t0,1),r.shape,flush=True)
if __name__=='__main__':
    d,a=int(sys.argv[1]),int(sys.argv[2]);p=ROOT/'bestest_traces';p.mkdir(exist_ok=True);run(d,a,p/f'd{d:03d}_a{a}.npz')
