"""GPU occupancy forecasting with chronological early stopping and calibration.

This is a forecast component study, not evidence of improved closed-loop control.
All methods see the same causal features. The final test is not loaded.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn


class Forecast(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs,256),nn.SiLU(),nn.Dropout(.1),
                                 nn.Linear(256,128),nn.SiLU(),nn.Linear(128,outputs))
    def forward(self,x):
        return self.net(x)


def calibration(logits, y):
    # One temperature and intercept, pooled across forecast horizons. No test fit.
    if len(np.unique(y)) != 2:
        raise ValueError('Calibration requires occupied and vacant examples')
    def objective(z):
        u = logits/np.exp(z[0])+z[1]
        return np.mean(np.logaddexp(0,u)-y*u)
    res = minimize(objective, [0.,0.], method='Nelder-Mead',
                   options={'maxiter':200,'xatol':1e-5,'fatol':1e-7})
    if not res.success or not np.isfinite(res.fun):
        raise RuntimeError(f'Calibration failed: {res.message}')
    return {'temperature':float(np.exp(res.x[0])), 'intercept':float(res.x[1]),
            'calibration_nll':float(res.fun)}


def predict(model,x,device):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(torch.as_tensor(x[i:i+8192],device=device)).cpu().numpy()
                               for i in range(0,len(x),8192)])


def metrics(p,y):
    p = np.clip(p,1e-6,1-1e-6)
    return {str(5*(h+1)):{'brier':float(np.mean((p[:,h]-y[:,h])**2)),
        'log_loss':float(np.mean(-y[:,h]*np.log(p[:,h])-(1-y[:,h])*np.log1p(-p[:,h]))),
        'positive_fraction':float(y[:,h].mean()), 'mean_probability':float(p[:,h].mean())}
        for h in [2,5,11,23,35]}


def main(args):
    if args.out.exists(): raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; do not silently run a supposed GPU experiment on CPU')
    device=torch.device(args.device)
    report={'status':'running','final_test_used':False,'torch':torch.__version__,
            'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU smoke test',
            'data_audit_sha256':hashlib.sha256((args.data/'audit.json').read_bytes()).hexdigest(),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'seeds':args.seeds,'studies':{},'comparison_scope':'development forecast metrics only'}
    def save(): (args.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    save(); started=time.monotonic()
    for study in args.studies:
        d={name:dict(np.load(args.data/study/f'{name}.npz')) for name in
           ['train','validation','calibration','development']}
        if args.smoke:
            d={k:{a:b[:min(len(b),1024)] for a,b in v.items()} for k,v in d.items()}
        sd=args.out/study;sd.mkdir()
        mean=d['train']['x'].mean(0);std=np.maximum(d['train']['x'].std(0),.05)
        for part in d.values():part['xn']=(part['x']-mean)/std
        x=torch.as_tensor(d['train']['xn'],device=device)
        y=torch.as_tensor(d['train']['y'],device=device)
        vx=torch.as_tensor(d['validation']['xn'],device=device)
        vy=torch.as_tensor(d['validation']['y'],device=device)
        runs=[]; ensemble=[]
        for seed in args.seeds:
            torch.manual_seed(seed);np.random.seed(seed)
            model=Forecast(x.shape[1],y.shape[1]).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
            best=float('inf');stale=0;history=[];checkpoint=None
            for epoch in range(args.epochs):
                model.train(); order=torch.randperm(len(x),device=device); losses=[]
                for ii in order.split(2048):
                    opt.zero_grad(set_to_none=True)
                    loss=nn.functional.binary_cross_entropy_with_logits(model(x[ii]),y[ii])
                    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
                    losses.append(float(loss.detach()))
                model.eval()
                with torch.inference_mode():
                    vl=sum(float(nn.functional.binary_cross_entropy_with_logits(model(a),b,reduction='sum'))
                        for a,b in zip(vx.split(8192),vy.split(8192)))/vy.numel()
                history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),'validation_loss':vl})
                if vl<best-1e-5:
                    best=vl;stale=0;checkpoint={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else:stale+=1
                if stale>=10:break
            model.load_state_dict(checkpoint)
            cal_logits=predict(model,d['calibration']['xn'],device)
            cal=calibration(cal_logits,d['calibration']['y'])
            dev_logits=predict(model,d['development']['xn'],device)
            probs=expit(dev_logits/cal['temperature']+cal['intercept']).astype('float32')
            ensemble.append(probs)
            torch.save({'state_dict':checkpoint,'mean':mean,'std':std,'calibration':cal,
                        'inputs':x.shape[1],'outputs':y.shape[1],'seed':seed},sd/f'model_seed_{seed}.pt')
            record={'seed':seed,'epochs':len(history),'best_validation_loss':best,
                    'calibration':cal,'history':history,'development':metrics(probs,d['development']['y'])}
            runs.append(record)
            print(json.dumps({'study':study,'seed':seed,'epochs':len(history),'development_brier_60':record['development']['60']['brier']}),flush=True)
        pred=np.mean(ensemble,axis=0)
        dev=d['development']
        np.savez_compressed(sd/'development_predictions.npz',p=pred,y=dev['y'],room=dev['room'],time=dev['time'])
        # Persistence and independently fitted logistic models are strong low-cost controls.
        persistence=np.repeat(dev['x'][:,0:1],y.shape[1],axis=1)
        logistic=np.empty_like(pred);coeff=[]
        for h in range(y.shape[1]):
            model=LogisticRegression(C=1.,max_iter=300,tol=1e-4)
            model.fit(d['train']['xn'],d['train']['y'][:,h])
            clog=model.decision_function(d['calibration']['xn'])[:,None]
            c=calibration(clog,d['calibration']['y'][:,h:h+1])
            logistic[:,h]=expit(model.decision_function(dev['xn'])/c['temperature']+c['intercept'])
            coeff.append({'coef':model.coef_.tolist(),'intercept':model.intercept_.tolist(),'calibration':c})
        np.savez_compressed(sd/'logistic_development.npz',p=logistic,room=dev['room'],time=dev['time'])
        (sd/'logistic.json').write_text(json.dumps({'mean':mean.tolist(),'std':std.tolist(),'horizons':coeff},indent=2))
        report['studies'][study]={'fits':runs,'ensemble':metrics(pred,dev['y']),
            'logistic':metrics(logistic,dev['y']),'persistence':metrics(persistence,dev['y']),
            'partition_sizes':{k:len(v['x']) for k,v in d.items()}}
        save()
    report.update(status='completed',elapsed_seconds=time.monotonic()-started,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0)
    save();print(json.dumps({'status':'completed','seconds':report['elapsed_seconds']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[101,202,303]);p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--studies',nargs='+',default=['07','10','30']);p.add_argument('--device',default='cuda')
    p.add_argument('--smoke',action='store_true');main(p.parse_args())
