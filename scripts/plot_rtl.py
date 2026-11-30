"""Plot actual simulated command-supervisor signals."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def vcd_signals(path, wanted):
    """Read scalar/vector value changes for selected named VCD signals."""
    scopes, codes, values = [], {}, {}
    now = 0
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line.startswith('$scope'):
            scopes.append(line.split()[2])
        elif line.startswith('$upscope'):
            scopes.pop()
        elif line.startswith('$var'):
            parts = line.split()
            name = '.'.join(scopes + [parts[4]])
            if name in wanted:
                codes[parts[3]] = name
                values[name] = []
        elif line.startswith('#'):
            now = int(line[1:])
        elif line and line[0] in '01xzXZ':
            value, code = line[0], line[1:]
            if code in codes:
                values[codes[code]].append((now / 3, float(int(value)) if value in '01' else np.nan))
        elif line and line[0] in 'bB':
            bits, code = line[1:].split()
            if code in codes:
                value = np.nan if any(x in bits.lower() for x in 'xz') else int(bits, 2)
                values[codes[code]].append((now / 3, float(value)))
    assert set(values) == set(wanted), (set(values), set(wanted))
    assert all(values.values())
    return values, now / 3


def waveform_plot(out, source):
    path = source / 'results/rtl/transport.vcd'
    wanted = ['tb.active_action', 'tb.frame_accepted', 'tb.link_fault']
    signals, end = vcd_signals(path, wanted)
    # The source testbench uses three delay units per complete cycle; these are
    # testbench cycles, not a measured physical frequency or hardware latency.
    tb = (source / 'results/rtl/transport.sv').read_text()
    assert '#1;clk=1;#1;clk=0;#1' in tb
    events = {}
    for name in wanted:
        events[name] = [{'cycle':t, 'value':None if np.isnan(v) else int(v)} for t,v in signals[name]]
    (out/'waveform_values.json').write_text(json.dumps(events,indent=2)+'\n')
    for name in ['tb.frame_accepted','tb.link_fault']:
        assert sum(v == 1 for _,v in signals[name]) > 0
    assert {v for _,v in signals['tb.active_action'] if np.isfinite(v)} == {0.,7.}
    assert signals['tb.active_action'][-1][1] == 0
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig, axes = plt.subplots(3,2,figsize=(9,4.5),sharex='col',sharey='row')
    fig.subplots_adjust(left=.10,right=.98,top=.88,bottom=.14,wspace=.16,hspace=.28)
    for col, limit in enumerate([(0,650),(0,end)]):
        for row, (name, label) in enumerate(zip(wanted,['Action code','Frame accepted','Link fault'])):
            ax = axes[row,col]
            series = signals[name] + [(end,signals[name][-1][1])]
            t,v = np.array(series).T
            if row == 0:
                ax.step(t,v,where='post',color='#16638a',lw=1.2)
                ax.set(ylim=(-.4,7.6),yticks=[0,7])
            else:
                spikes=[t for t,v in signals[name] if v == 1]
                ax.vlines(spikes,0,1,color='#48535a' if row==1 else '#9b503b',lw=.8)
                ax.set(ylim=(-.05,1.15),yticks=[0,1])
            if col == 0:ax.set_ylabel(label)
            ax.set_xlim(*limit);ax.grid(axis='y',color='#e6e6e6',lw=.5)
        axes[-1,col].set_xlabel('Testbench cycles')
    axes[0,0].set_title('a  Packet validation and recovery',loc='left',fontweight='bold',fontsize=9.5,pad=13)
    axes[0,1].set_title('b  Complete trace, including timeout',loc='left',fontweight='bold',fontsize=9.5,pad=13)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'rtl_waveforms.{ext}',dpi=230)
    plt.close(fig)

