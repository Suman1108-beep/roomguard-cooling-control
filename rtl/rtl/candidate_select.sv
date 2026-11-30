// MIT License. Conservative integer selection; this does not prove plant safety.
module candidate_select #(parameter integer N = 7) (
    input wire healthy,
    input wire [N*16-1:0] gains_wh,
    input wire [N*16-1:0] exposure_mkh,
    input wire [N*16-1:0] temperature_margin_ck,
    input wire [N*8-1:0] actions,
    input wire [15:0] budget_mkh,
    input wire signed [15:0] minimum_wh,
    output reg [7:0] selected_action,
    output reg [7:0] selected_index
);
    integer i;
    reg signed [16:0] best;
    reg signed [15:0] gain, margin;
    reg [15:0] risk;
    reg [7:0] code;
    always @* begin
        best = -17'sd32769;
        selected_action = 0;
        selected_index = 8'hff;
        gain = 0; margin = 0; risk = 0; code = 0;
        for (i = 0; i < N; i = i + 1) begin
            gain = $signed(gains_wh[i*16 +: 16]);
            risk = exposure_mkh[i*16 +: 16];
            margin = $signed(temperature_margin_ck[i*16 +: 16]);
            code = actions[i*8 +: 8];
            if (healthy && minimum_wh > 0 && code != 0 && gain >= minimum_wh
                && $signed({gain[15], gain}) > best
                && risk <= budget_mkh && margin <= 0) begin
                best = {gain[15], gain};
                selected_action = code;
                selected_index = i[7:0];
            end
        end
    end
endmodule
