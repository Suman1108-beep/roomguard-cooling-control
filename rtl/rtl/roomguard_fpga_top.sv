// Board-independent byte-stream interface. UART/SPI physical I/O and pin/timing
// constraints must be supplied after choosing a real FPGA board.
// Timeout ticks are generated from this FPGA clock, not the host's heartbeat.
module roomguard_fpga_top #(
    parameter integer CLOCKS_PER_TICK = 50000000,
    parameter integer TIMEOUT_TICKS = 3,
    parameter integer MAX_AGE_TICKS = 2
) (
    input wire clk, rst, rx_start, rx_valid,
    input wire [7:0] rx_data,
    output wire [7:0] active_action,
    output wire frame_accepted, link_fault
);
    localparam integer CW = CLOCKS_PER_TICK > 1 ? $clog2(CLOCKS_PER_TICK) : 1;
    reg [CW-1:0] counter;
    reg [31:0] now_tick;
    wire tick = counter == CW'(CLOCKS_PER_TICK-1);
    always @(posedge clk) begin
        if(rst) begin counter<=0; now_tick<=0; end
        else if(tick) begin counter<=0; now_tick<=now_tick+1; end
        else counter<=counter+1;
    end
    wire packet_healthy;
    wire [111:0] gains_wh, exposure_mkh, temperature_margin_ck;
    wire [55:0] actions;
    wire [15:0] budget_mkh;
    wire signed [15:0] minimum_wh;
    wire [7:0] selected_index;
    wire [31:0] age;
    frame_receiver #(.MAX_AGE_TICKS(MAX_AGE_TICKS)) receiver (
        .clk(clk),.rst(rst),.rx_start(rx_start),.rx_valid(rx_valid),.rx_data(rx_data),
        .now_tick(now_tick),.frame_valid(frame_accepted),.frame_fault(link_fault),
        .packet_healthy(packet_healthy),.gains_wh(gains_wh),.exposure_mkh(exposure_mkh),
        .temperature_margin_ck(temperature_margin_ck),.actions(actions),
        .budget_mkh(budget_mkh),.minimum_wh(minimum_wh));
    roomguard_guard #(.TIMEOUT_TICKS(TIMEOUT_TICKS)) guard (
        .clk(clk),.rst(rst),.tick(tick),.frame_valid(frame_accepted),
        .healthy(packet_healthy && !link_fault),
        .gains_wh(gains_wh),.exposure_mkh(exposure_mkh),
        .temperature_margin_ck(temperature_margin_ck),.actions(actions),
        .budget_mkh(budget_mkh),.minimum_wh(minimum_wh),.active_action(active_action),
        .selected_index(selected_index),.age(age));
    // Internal diagnostic signals are intentionally not physical I/O ports.
    wire unused_diagnostics = &{1'b0, selected_index, age};
endmodule
