"""Import locally held external inputs into git-ignored paths; never publish them."""
import argparse, hashlib, json, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FILES=['data/building/melbourne_design_days.epJSON','data/weather/AUS_VIC.Melbourne.948660_IWEC.epw',
       'data/development_v2/07/presence_pretest.csv','results/forecast_v1/07/development_predictions_ns.npz']

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);a=p.parse_args()
    source=a.workspace.expanduser().resolve()/'work/visit_controller'
    expected=json.loads((ROOT/'provenance/external_input_hashes.json').read_text())
    for name in FILES:
        path=source/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected[name]:
            raise ValueError('Missing or mismatched archived input: '+name)
        target=ROOT/'controller'/name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=expected[name]:
            raise FileExistsError('Refusing to replace different local input: '+str(target))
    for name in FILES:
        target=ROOT/'controller'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(source/name,target)
    print('Verified and imported four external inputs into git-ignored paths. No external data were staged for publication.')

if __name__=='__main__':main()
