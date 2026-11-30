"""CPU predictor/quantization check on archived BOPTEST commissioning/test traces.

This is offline one-step prediction. It is NOT a new closed-loop intervention
experiment. A predicted per-zone electrical share is a modelling device, not
independently measured zone power. No transformer checkpoint is retrained here.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from roomguard.fixed import q16, dot_q12


def read_case(root, case, days):
    n = 5 if case == 'office' else 1
    xx, yy = [], []
    for day in days:
        for action in range(4):
            a = np.load(root / case / f'd{day:03d}_a{action}.npz')['trajectory']
            assert a.shape[1] == 5 + 6*n
            current, following = a[:-1],a[1:]
            t = current[:,1:1+n]
            out = current[:,n+1:n+2]
            solar = current[:,n+2:n+3]
            occupancy = (following[:,5+4*n:5+5*n] > 0).astype(float)
            sp = following[:,5+3*n:5+4*n] + following[:,-n:] * (.5 if action == 2 else 2.)
            power = np.broadcast_to(current[:,n+3:n+4]/n,t.shape)
            x = np.stack([np.ones_like(t), (out-t)/10, (t.mean(1,keepdims=True)-t)/5,
                          np.broadcast_to(solar/1000,t.shape), occupancy,
                          np.maximum(t-sp+.15,0),power],axis=-1)
            y = np.stack([following[:,1:1+n]-t,
                          np.broadcast_to(following[:,n+3:n+4]/n,t.shape)],axis=-1)
            xx.append(x); yy.append(y)
    return np.concatenate(xx),np.concatenate(yy)


def fit(root, case, out):
    train_days=list(range(121,196,4)); test_days=list(range(207,276,2))
    x,y=read_case(root,case,train_days)
    v,target=read_case(root,case,test_days)
    xm=x.mean(0);xs=np.maximum(x.std(0),.01);xm[:,0]=0;xs[:,0]=1
    ym=y.mean(0);ys=np.maximum(y.std(0),.01)
    a=(x-xm)/xs;b=(y-ym)/ys;z=(v-xm)/xs
    w=[]
    for zone in range(x.shape[1]):
        design=a[:,zone]
        normal=np.einsum('ni,nj->ij',design,design)+np.eye(design.shape[1])
        rhs=np.einsum('ni,nj->ij',design,b[:,zone])
        w.append(np.linalg.solve(normal,rhs))
    w=np.asarray(w)
    pred=np.einsum('nzf,zfo->nzo',z,w)*ys+ym
    qweights=np.rint(w*4096).astype(np.int64)
    if np.any((qweights < -32768)|(qweights > 32767)):
        raise ValueError('Learned weights exceed Q4.12 range; rescale before export')
    valid=np.all((z>=-8)&(z<8),axis=-1)
    qz=np.clip(np.rint(z*4096),-32768,32767).astype(np.int64)
    raw=np.einsum('nzf,zfo->nzo',qz,qweights)
    shifted=raw >> 12
    output_valid=np.all((shifted>=-32768)&(shifted<=32767),axis=-1)
    accepted=valid&output_valid
    qp=np.clip(shifted,-32768,32767)/4096*ys+ym
    error=pred-target
    quant=qp-pred
    result=dict(case=case,source='archived_BOPTEST_v0.9.0_feedback_traces',
        assessment='offline_one_step_prediction_on_previously_scored_dates',
        new_closed_loop_results=False, train_days=train_days, test_days=test_days,
        train_intervals=len(x), test_intervals=len(v), zones=x.shape[1],
        temperature_rmse_k=float(np.sqrt(np.mean(error[...,0]**2))),
        plant_power_rmse_kw=float(np.sqrt(np.mean((pred[...,1].sum(1)-target[...,1].sum(1))**2))),
        fixed_minus_float_temperature_rmse_k_valid=float(np.sqrt(np.mean(quant[...,0][accepted]**2))),
        fixed_minus_float_power_share_rmse_kw_valid=float(np.sqrt(np.mean(quant[...,1][accepted]**2))),
        out_of_range_feature_rows=int((~valid).sum()),
        saturating_output_rows=int((~output_valid).sum()),
        total_zone_rows=int(valid.size),
        invalid_feature_policy='reject hardware prediction and use native fallback; clipped results are not admissible',
        power_target='total plant electricity divided by number of zones; not zone-metered power',
        feature_mean=xm.tolist(),feature_scale=xs.tolist(),target_mean=ym.tolist(),
        target_scale=ys.tolist(),weights=w.tolist(),weights_q12=qweights.tolist())
    (out/f'{case}_archived_predictor.json').write_text(json.dumps(result,indent=2)+'\n')
    # Real archived-data vectors supplement the independently generated fixture
    # vectors. They verify arithmetic only; rejected ranges are recorded above.
    vectors=[]
    for row in np.linspace(0,len(z)-1,300,dtype=int):
        for zone in range(x.shape[1]):
            if not accepted[row,zone]:continue
            for output in range(2):
                xx=qz[row,zone].tolist();ww=qweights[zone,:,output].tolist()
                vectors.append(dict(x=xx,weights=ww,expected=dot_q12(xx,ww)))
    (out/f'{case}_archived_mac_vectors.json').write_text(json.dumps(vectors))
    return {k:result[k] for k in ['case','train_intervals','test_intervals','temperature_rmse_k',
        'plant_power_rmse_kw','fixed_minus_float_temperature_rmse_k_valid',
        'out_of_range_feature_rows','saturating_output_rows','total_zone_rows']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--traces',required=True);p.add_argument('--output',default='results')
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    summaries=[fit(Path(args.traces),case,out) for case in ['office','bestest']]
    (out/'archived_prediction_summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
