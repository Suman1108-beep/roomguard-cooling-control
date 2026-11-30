// Hybrid top: CPU supplies an atomic candidate frame; FPGA selects and expires it.
// Transport CRC, sequence ordering and sensor-quality checks precede frame_valid.
module roomguard_guard #(parameter integer N = 7, parameter integer TIMEOUT_TICKS = 3) (
    input wire clk, rst, tick, frame_valid, healthy,
    input wire [N*16-1:0] gains_wh, exposure_mkh, temperature_margin_ck,
    input wire [N*8-1:0] actions,
    input wire [15:0] budget_mkh,
    input wire signed [15:0] minimum_wh,
    output wire [7:0] active_action,
    output wire [7:0] selected_index,
    output wire [31:0] age
);
    wire [7:0] proposed_action;
    candidate_select #(.N(N)) selector (
        .healthy(healthy), .gains_wh(gains_wh), .exposure_mkh(exposure_mkh),
        .temperature_margin_ck(temperature_margin_ck), .actions(actions),
        .budget_mkh(budget_mkh), .minimum_wh(minimum_wh),
        .selected_action(proposed_action), .selected_index(selected_index));
    command_watchdog #(.TIMEOUT_TICKS(TIMEOUT_TICKS)) watchdog (
        .clk(clk), .rst(rst), .tick(tick), .frame_valid(frame_valid),
        .healthy(healthy), .proposed_action(proposed_action),
        .active_action(active_action), .age(age));
endmodule
