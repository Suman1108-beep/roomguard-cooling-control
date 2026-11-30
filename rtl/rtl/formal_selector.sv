module formal_selector (
    input wire healthy,
    input wire [111:0] gains_wh, exposure_mkh, temperature_margin_ck,
    input wire [55:0] actions,
    input wire [15:0] budget_mkh,
    input wire signed [15:0] minimum_wh
);
    wire [7:0] selected_action, selected_index;
    candidate_select dut(.*);
    integer i;
    reg eligible, any_eligible;
    reg signed [15:0] gain;
    always @* begin
        any_eligible = 0;
        if (!healthy || minimum_wh <= 0) assert(selected_action == 0);
        if (selected_action == 0) assert(selected_index == 255);
        if (selected_action != 0) begin
            assert(selected_index < 7);
            assert(healthy && minimum_wh > 0);
        end
        for (i=0; i<7; i=i+1) begin
            gain = $signed(gains_wh[i*16 +: 16]);
            eligible = healthy && minimum_wh > 0 && actions[i*8 +: 8] != 0
                && gain >= minimum_wh && exposure_mkh[i*16 +: 16] <= budget_mkh
                && $signed(temperature_margin_ck[i*16 +: 16]) <= 0;
            any_eligible = any_eligible || eligible;
            if (selected_index == i) begin
                assert(eligible);
                assert(selected_action == actions[i*8 +: 8]);
            end
        end
        assert(any_eligible == (selected_action != 0));
    end
endmodule
