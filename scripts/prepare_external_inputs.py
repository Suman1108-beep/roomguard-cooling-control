"""Prepare recorded-presence replay from separately acquired GlobalOB and IWEC archives.

No automatic network download or redistribution is performed. The user supplies
the versioned archives and an EnergyPlus 26.2.0 installation. Final-test labels
are excluded by the same source reader used in the recorded study.
"""
import argparse, hashlib, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'controller/src'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--globalob-zip',type=Path,required=True);p.add_argument('--weather-zip',type=Path,required=True)
    a=p.parse_args();project=ROOT/'controller';engine=Path(os.environ.get('ENERGYPLUS_ROOT','')).expanduser().resolve()
    executable=engine/('energyplus.exe' if os.name=='nt' else 'energyplus')
    if not executable.is_file():raise FileNotFoundError('Set ENERGYPLUS_ROOT to EnergyPlus 26.2.0')
    presence=project/'data/development_v2/07/presence_pretest.csv';forecast=project/'results/forecast_v1/07/development_predictions_ns.npz'
    if presence.exists() or forecast.exists():raise FileExistsError('Inputs already exist; preserve them or use a separate clone')
    metadata=json.loads((ROOT/'provenance/globalob_v6_metadata.json').read_text())
    source_record=next(f for f in metadata['files'] if f['id']==34066322)
    archive_hash=hashlib.md5()
    with a.globalob_zip.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):archive_hash.update(chunk)
    if archive_hash.hexdigest()!=source_record['supplied_md5']:raise ValueError('GlobalOB v6 archive checksum mismatch')
    import numpy as np
    import pandas as pd
    import torch
    from scipy.special import expit
    from prepare_data import read_grid,features
    from train_forecast import Forecast
    expected=json.loads((ROOT/'provenance/external_input_hashes.json').read_text())
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        with zipfile.ZipFile(a.globalob_zip) as z:
            data=z.read('in-situ/07/Occupancy_Measurement.csv')
        if hashlib.sha256(data).hexdigest()!=json.loads((ROOT/'provenance/occupancy_partition_audit.json').read_text())['studies']['07']['sha256']:
            raise ValueError('Study 07 source checksum mismatch')
        source=tmp/'occupancy.csv';source.write_bytes(data)
        wide,_=read_grid(source,'07')
        if wide.index.max()>=pd.Timestamp('2020-02-24'):raise ValueError('Sealed final data reached preparation')
        presence.parent.mkdir(parents=True,exist_ok=True);wide.to_csv(presence,index_label='bin_start')
        weather=project/'data/weather';weather.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(a.weather_zip) as z:
            epw=z.read('AUS_VIC.Melbourne.948660_IWEC.epw')
            if hashlib.sha256(epw).hexdigest()!=expected['data/weather/AUS_VIC.Melbourne.948660_IWEC.epw']:
                raise ValueError('Weather checksum mismatch')
            (weather/'AUS_VIC.Melbourne.948660_IWEC.epw').write_bytes(epw)
            ddy=z.read('AUS_VIC.Melbourne.948660_IWEC.ddy').decode('latin-1')
        base=engine/'ExampleFiles/5ZoneAirCooled.idf';objects=[]
        for obj in base.read_text().split(';'):
            clean='\n'.join(line.split('!')[0] for line in obj.splitlines()).strip()
            if clean.split(',')[0].strip().lower() in ('version','building','globalgeometryrules'):objects.append(clean+';')
        stub=tmp/'melbourne_design_days.idf';stub.write_text(ddy+'\n'+'\n'.join(objects))
        subprocess.run([str(executable),'--convert-only','-d',str(project/'data/building'),str(stub)],check=True)
    # Rebuild only causal probabilities needed for the later demonstration/study.
    # No future occupancy target arrays are needed or saved here.
    mask=(wide.index>=pd.Timestamp('2020-02-05'))&(wide.index<pd.Timestamp('2020-02-24'))
    xs=[];times=[];rooms=[]
    for room in range(1,6):
        x=features(wide[room]);valid=mask&np.isfinite(x).all(axis=1)
        xs.append(x[valid]);times.append(wide.index[valid].as_unit('ns').asi8);rooms.append(np.full(valid.sum(),room,dtype='int16'))
    x=np.concatenate(xs);predictions=[];torch.set_num_threads(2)
    trusted=json.loads((ROOT/'provenance/imported_source_hashes.json').read_text())
    for seed in [101,202,303]:
        path=project/f'results/forecast_v1/07/model_seed_{seed}.pt'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=trusted[str(path.relative_to(ROOT))]:raise ValueError('Checkpoint checksum mismatch')
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        model=Forecast(checkpoint['inputs'],checkpoint['outputs']).eval();model.load_state_dict(checkpoint['state_dict'])
        xn=(x-checkpoint['mean'])/checkpoint['std']
        with torch.inference_mode():logits=np.concatenate([model(torch.as_tensor(xn[i:i+4096],dtype=torch.float32)).numpy() for i in range(0,len(xn),4096)])
        c=checkpoint['calibration'];predictions.append(expit(logits/c['temperature']+c['intercept']).astype('float32'))
    np.savez_compressed(forecast,time=np.concatenate(times),room=np.concatenate(rooms),p=np.mean(predictions,axis=0))
    audit={'source_version':'GlobalOB v6 study 07','source_archive_md5':archive_hash.hexdigest(),'final_test_used':False,
           'forecast_origins':len(x),'device':'cpu','training_performed':False,'future_labels_saved':False,
           'scope':'Rebuilt causal forecast subset; not the original full cache byte-for-byte'}
    (project/'data/development_v2/input_preparation.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Inputs prepared. Run: python run.py controller')

if __name__=='__main__':main()
