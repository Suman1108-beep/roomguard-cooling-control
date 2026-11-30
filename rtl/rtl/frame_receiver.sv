// RG01 byte-frame receiver. rx_start precedes the first rx_valid byte.
// Candidate data are committed atomically only after CRC/sequence/age checks.
module frame_receiver #(parameter integer MAX_AGE_TICKS = 2) (
    input wire clk, rst, rx_start, rx_valid,
    input wire [7:0] rx_data,
    input wire [31:0] now_tick,
    output reg frame_valid, frame_fault, packet_healthy,
    output reg [111:0] gains_wh, exposure_mkh, temperature_margin_ck,
    output reg [55:0] actions,
    output reg [15:0] budget_mkh,
    output reg signed [15:0] minimum_wh
);
    reg collecting, seen_sequence;
    reg [6:0] count;
    reg [527:0] payload;
    reg [31:0] crc, last_sequence;
    reg [23:0] received_crc;
    wire [31:0] sequence_id = payload[32 +: 32];
    wire [31:0] stamp = payload[64 +: 32];
    wire [7:0] health_byte = payload[96 +: 8];
    integer i, j;
    reg actions_in_range;
    function automatic [31:0] crc_next;
        input [31:0] old_crc;
        input [7:0] byte_value;
        reg [31:0] c;
        integer b;
        begin
            c = old_crc ^ {24'd0, byte_value};
            for(b=0;b<8;b=b+1)
                c = c[0] ? ((c >> 1) ^ 32'hedb88320) : (c >> 1);
            crc_next = c;
        end
    endfunction
    // Pure combinational CRC calculation; state is committed on the clock edge.
    wire [31:0] updated_crc = crc_next(crc, rx_data);
    always @* begin
        actions_in_range = 1;
        for(j=0;j<7;j=j+1)
            if(payload[184+j*56 +: 8] > 7) actions_in_range = 0;
    end
    always @(posedge clk) begin
        if(rst) begin
            collecting<=0; seen_sequence<=0; count<=0; payload<=0;
            crc<=32'hffffffff; received_crc<=0; last_sequence<=0;
            frame_valid<=0; frame_fault<=0; packet_healthy<=0;
            gains_wh<=0; exposure_mkh<=0; temperature_margin_ck<=0;
            actions<=0; budget_mkh<=0; minimum_wh<=1;
        end else begin
            frame_valid<=0; frame_fault<=0;
            if(rx_start) begin
                if(collecting) frame_fault<=1;
                collecting<=1; count<=0; crc<=32'hffffffff;
                received_crc<=0; payload<=0;
            end else if(rx_valid && collecting) begin
                if(count < 66) begin
                    payload[count*8 +: 8]<=rx_data;
                    crc<=updated_crc;
                end else if(count < 69) begin
                    received_crc[(count-66)*8 +: 8]<=rx_data;
                end
                if(count == 69) begin
                    collecting<=0;
                    if({rx_data,received_crc[23:0]} == ~crc
                        && payload[31:0] == 32'h31304752
                        && health_byte <= 1
                        && $signed(payload[120 +: 16]) > 0
                        && (!seen_sequence || sequence_id > last_sequence)
                        && now_tick >= stamp && now_tick-stamp <= MAX_AGE_TICKS
                        && actions_in_range) begin
                        frame_valid<=1; seen_sequence<=1; last_sequence<=sequence_id;
                        packet_healthy<=health_byte[0];
                        budget_mkh<=payload[104 +: 16];
                        minimum_wh<=payload[120 +: 16];
                        for(i=0;i<7;i=i+1) begin
                            gains_wh[i*16 +: 16]<=payload[136+i*56 +: 16];
                            exposure_mkh[i*16 +: 16]<=payload[152+i*56 +: 16];
                            temperature_margin_ck[i*16 +: 16]<=payload[168+i*56 +: 16];
                            actions[i*8 +: 8]<=payload[184+i*56 +: 8];
                        end
                    end else frame_fault<=1;
                end else count<=count+1;
            end
        end
    end
endmodule
