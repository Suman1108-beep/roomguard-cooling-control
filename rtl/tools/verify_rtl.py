"""Compare RTL against independent Python vectors, lint, prove and synthesize.

Run from the prototype root: python tools/verify_rtl.py --results results
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roomguard.fixed import select_fixed, dot_q12, Watchdog


def packed_hex(values, width):
    total = sum((int(v) & ((1 << width) - 1)) << (width * i) for i, v in enumerate(values))
    return f'{total:0{len(values)*width//4}x}'


def execute(command, log, timeout=120):
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=timeout)
    Path(log).write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f'{command[0]} failed. See {log}\n{result.stdout[-2000:]}{result.stderr[-2000:]}')
    return result.stdout + result.stderr


def simulate(tb, files, build, name):
    source = build / (name + '.sv'); source.write_text(tb)
    binary = build / (name + '.vvp')
    execute(['iverilog', '-g2012', '-s', 'tb', '-o', str(binary), str(source), *files], build / (name + '_compile.log'))
    return execute(['vvp', str(binary)], build / (name + '.log'))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--results', default='results'); args = p.parse_args()
    results = (ROOT / args.results).resolve(); build = results / 'rtl'; build.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261122)
    frames = json.loads((results / 'controller_frames.json').read_text())
    observed_count = len(frames)
    for _ in range(10000):
        rows = [(rng.randint(-32768, 32767), rng.randint(0, 65535),
                 rng.randint(-32768, 32767), rng.randint(0, 255)) for i in range(7)]
        healthy, budget, minimum = rng.choice([0, 1]), rng.randint(0, 65535), rng.randint(1, 32767)
        a, i = select_fixed(rows, budget, minimum, healthy)
        frames.append(dict(packed=rows, healthy=healthy, budget=budget, minimum=minimum,
                           expected_action=a, expected_index=i))
    vector_file = build / 'selector_vectors.txt'
    with vector_file.open('w') as fp:
        for f in frames:
            columns = list(zip(*f['packed']))
            fp.write(' '.join([packed_hex(columns[j], 8 if j == 3 else 16) for j in range(4)])
                     + f" {int(f['healthy'])} {f['budget']:04x} {f['minimum']:04x} {f['expected_action']:02x} {f['expected_index']:02x}\n")
    tb = f'''module tb;
reg healthy; reg [111:0] gains_wh, exposure_mkh, temperature_margin_ck;
reg [55:0] actions; reg [15:0] budget_mkh; reg signed [15:0] minimum_wh;
wire [7:0] selected_action, selected_index;
reg [7:0] ea,ei; integer fp, n, count;
candidate_select dut(.*);
initial begin
fp=$fopen("{vector_file}","r"); count=0;
while (!$feof(fp)) begin
n=$fscanf(fp,"%h %h %h %h %d %h %h %h %h\\n", gains_wh,exposure_mkh,temperature_margin_ck,actions,healthy,budget_mkh,minimum_wh,ea,ei);
if(n==9) begin #1;
if (selected_action !== ea || selected_index !== ei) $fatal(1,"selector mismatch %0d",count);
count=count+1; end
end
if(count != {len(frames)}) $fatal(1,"wrong vector count");
$display("PASS selector %0d",count); $finish; end
endmodule'''
    simulate(tb, ['rtl/candidate_select.sv'], build, 'selector')

    mac = json.loads((results / 'mac_vectors.json').read_text())
    model_vectors = len(mac)
    archived_vectors = 0
    for path in sorted(results.glob('*_archived_mac_vectors.json')):
        additional = json.loads(path.read_text())
        mac.extend(additional)
        archived_vectors += len(additional)
    for _ in range(2000):
        x, w = [rng.randint(-32768,32767) for i in range(7)], [rng.randint(-32768,32767) for i in range(7)]
        mac.append(dict(x=x, weights=w, expected=dot_q12(x,w)))
    mac_file = build / 'mac_vectors.txt'
    mac_file.write_text(''.join(f"{packed_hex(v['x'],16)} {packed_hex(v['weights'],16)} {v['expected'] & 65535:04x}\n" for v in mac))
    tb = f'''module tb;
reg [111:0] x,weights; wire signed [15:0] y; reg [15:0] expected; integer fp,n,count;
mac_q12 dut(.*);
initial begin fp=$fopen("{mac_file}","r"); count=0;
while(!$feof(fp)) begin n=$fscanf(fp,"%h %h %h\\n",x,weights,expected);
if(n==3) begin #1; if(y !== expected) $fatal(1,"MAC mismatch %0d",count); count=count+1; end end
if(count != {len(mac)}) $fatal(1,"wrong count");
$display("PASS MAC %0d",count); $finish; end endmodule'''
    simulate(tb, ['rtl/mac_q12.sv'], build, 'mac')

    # Test sequential top, including selection, timeout and healthy override.
    ref = Watchdog(3); sequence = []
    for k in range(500):
        reset = k == 0 or k % 101 == 0
        fresh = rng.random() < .25
        healthy = rng.random() >= .08
        tick = rng.random() < .85
        proposed = rng.randint(1, 7)
        if reset:
            ref = Watchdog(3); expected = 0
        elif not healthy or fresh or tick:
            expected = ref.step(fresh, proposed, healthy)
        else:
            expected = ref.action
        sequence.append((reset, fresh, healthy, tick, proposed, expected, ref.age))
    stim = '\n'.join(f'rst={int(a)}; frame_valid={int(b)}; healthy={int(c)}; tick={int(d)}; actions=56\'h{e:014x}; #1; clk=1; #1; if(active_action!==8\'d{f} || age!==32\'d{g}) $fatal(1,"watchdog step {i}"); clk=0; #1;'
        for i,(a,b,c,d,e,f,g) in enumerate(sequence))
    tb = f'''module tb;
reg clk=0,rst,tick,frame_valid,healthy;
reg [111:0] gains_wh=112'd10,exposure_mkh=0,temperature_margin_ck=0;
reg [55:0] actions; reg [15:0] budget_mkh=200; reg signed [15:0] minimum_wh=1;
wire [7:0] active_action,selected_index; wire [31:0] age;
roomguard_guard dut(.*);
initial begin $dumpfile("{build / 'guard.vcd'}"); $dumpvars(0,tb);
{stim}
$display("PASS integrated watchdog 500"); $finish; end endmodule'''
    simulate(tb, ['rtl/candidate_select.sv','rtl/command_watchdog.sv','rtl/roomguard_guard.sv'], build, 'guard')

    execute(['verilator','--lint-only','--Wall','--top-module','roomguard_guard',
             'rtl/candidate_select.sv','rtl/command_watchdog.sv','rtl/roomguard_guard.sv'], build/'lint_guard.log')
    execute(['verilator','--lint-only','--Wall','--top-module','mac_q12','rtl/mac_q12.sv'], build/'lint_mac.log')
    formal = execute(['yosys','-Q','-T','-p',
        'read_verilog -formal -sv rtl/candidate_select.sv rtl/formal_selector.sv; '
        'prep -top formal_selector; flatten; chformal -lower; sat -verify -prove-asserts'], build/'formal_selector.log')
    if 'SUCCESS' not in formal:
        raise RuntimeError('Formal success marker missing')
    for top, files in [('roomguard_guard','rtl/candidate_select.sv rtl/command_watchdog.sv rtl/roomguard_guard.sv'),
                       ('mac_q12','rtl/mac_q12.sv')]:
        execute(['yosys','-Q','-T','-p', f'read_verilog -sv {files}; synth -noabc -top {top}; '
                 f'check; tee -o {build / (top + "_stat.json")} stat -json; '
                 f'write_json {build / (top + "_netlist.json")}'], build/(top+'_synth.log'))
    report = dict(status='passed', controller_trace_frames=observed_count,
        randomized_selector_frames=10000, selector_vectors=len(frames),
        trained_model_mac_vectors=model_vectors, randomized_mac_vectors=2000,
        archived_boptest_mac_vectors=archived_vectors,
        mac_vectors=len(mac), integrated_watchdog_cycles=500,
        formal_selector='all-input combinational admission, selected-code consistency, and existence of a command iff an eligible candidate exists proven by SAT; maximum-benefit and tie behaviour checked by reference vectors',
        synthesis='generic Yosys logic synthesis without ABC mapping; no selected FPGA or timing closure',
        measured_board_power=False, physical_HIL=False,
        entire_MPC_in_FPGA=False, fixed_MAC_in_closed_loop=False)
    (results/'rtl_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
