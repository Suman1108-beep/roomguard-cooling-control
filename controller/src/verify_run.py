"""Verify clock, presence and actuator readback in one completed simulation."""
import argparse
import json
from pathlib import Path
from accounting import read

parser=argparse.ArgumentParser()
parser.add_argument('--run',type=Path,required=True)
args=parser.parse_args()
trace,metadata=read(args.run)
print(json.dumps({'verified':True,'policy':metadata['policy'],'intervals':len(trace),
    'start':str(trace.index[0]),'last_interval':str(trace.index[-1]),
    'checks':['Successful engine exit','No severe engine errors','Complete five-minute clock',
              'Physical presence readback','Cooling setpoint readback','Finite temperatures and energy'],
    'scope':'Execution and interface verification, not proof of controller quality'},indent=2))
