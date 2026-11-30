"""Byte-stream FPGA-top tests: CRC, order, age, code bounds and independent timeout."""
import json
import struct
import zlib
from pathlib import Path
from verify_rtl import ROOT, simulate, execute
from roomguard.link import encode_frame


def main():
    build=ROOT/'results'/'rtl'; build.mkdir(parents=True,exist_ok=True)
    rows=[(10+i,100,-1,i+1) for i in range(7)]
    correct=encode_frame(1,0,rows)
    corrupt=bytearray(encode_frame(2,0,rows));corrupt[22]^=1
    bad_magic=bytearray(encode_frame(2,0,rows));bad_magic[:4]=b'BAD!'
    bad_magic[-4:]=struct.pack('<I',zlib.crc32(bad_magic[:-4]))
    bad_codes=rows.copy();bad_codes[3]=(14,100,-1,8)
    packets=[('valid',correct,7,1,0),('corrupt_crc',bytes(corrupt),0,0,1),
             ('replay',correct,0,0,1),('future',encode_frame(2,1000,rows),0,0,1),
             ('bad_magic',bytes(bad_magic),0,0,1),
             ('unsupported_action',encode_frame(2,0,bad_codes),0,0,1),
             ('unhealthy',encode_frame(2,0,rows,healthy=False),0,1,0),
             ('recovery',encode_frame(3,0,rows),7,1,0)]
    def stimulus(name,packet,action,accepted,fault):
        text='before_accept=accept_count; before_fault=fault_count; rx_start=1; cycle(); rx_start=0;\n'
        text+='\n'.join(f"rx_valid=1; rx_data=8'h{b:02x}; cycle();" for b in packet)
        text+='\nrx_valid=0; repeat(3) cycle();\n'
        text+=f'if(active_action!==8\'d{action} || accept_count-before_accept!={accepted} || fault_count-before_fault!={fault}) $fatal(1,"packet {name}: action=%0d accepted=%0d fault=%0d",active_action,accept_count-before_accept,fault_count-before_fault);\n'
        return text
    body='\n'.join(stimulus(*p) for p in packets)
    body+='repeat(3005) cycle(); if(active_action!==0) $fatal(1,"independent clock timeout");\n'
    body+=stimulus('stale',encode_frame(4,0,rows),0,0,1)
    body+=stimulus('fresh_after_timeout',encode_frame(4,3,rows),7,1,0)
    body+='rx_start=1;cycle();rx_start=0;rx_valid=1;rx_data=8\'h52;cycle();rx_valid=0; repeat(3005) cycle(); if(active_action!==0) $fatal(1,"truncated packet timeout");\n'
    tb=f'''module tb;
reg clk=0,rst=1,rx_start=0,rx_valid=0; reg[7:0]rx_data=0;
wire [7:0]active_action;wire frame_accepted,link_fault;
integer accept_count=0,fault_count=0,before_accept,before_fault;
roomguard_fpga_top #(.CLOCKS_PER_TICK(1000)) dut(.*);
always @(posedge clk) begin
if(frame_accepted) accept_count<=accept_count+1;
if(link_fault) fault_count<=fault_count+1;
end
task cycle;begin #1;clk=1;#1;clk=0;#1;end endtask
initial begin $dumpfile("{build/'transport.vcd'}");$dumpvars(0,tb);
cycle();rst=0;cycle();
{body}
$display("PASS byte-stream transport: 10 packet scenarios and 2 timeout cases");$finish;
end endmodule'''
    sources=['rtl/candidate_select.sv','rtl/command_watchdog.sv','rtl/roomguard_guard.sv',
             'rtl/frame_receiver.sv','rtl/roomguard_fpga_top.sv']
    simulate(tb,sources,build,'transport')
    execute(['verilator','--lint-only','--Wall','--top-module','roomguard_fpga_top',*sources],build/'lint_transport.log')
    execute(['yosys','-Q','-T','-p', 'read_verilog -sv '+' '.join(sources)+'; '
             f'synth -noabc -top roomguard_fpga_top; check; tee -o {build/"fpga_top_stat.json"} stat -json; '
             f'write_json {build/"fpga_top_netlist.json"}'],build/'fpga_top_synth.log')
    report=dict(status='passed',packet_scenarios=10,timeout_cases=2,
        coverage=['CRC corruption','replay','future timestamp','stale timestamp','bad magic',
                  'unsupported action','unhealthy telemetry','recovery','valid selection',
                  'independent-clock timeout','truncated packet timeout'],
        board_specific_io='not implemented; byte stream needs board UART/SPI bridge',
        hardware_tested=False)
    (ROOT/'results'/'transport_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
