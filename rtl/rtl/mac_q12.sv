// Signed Q4.12 inputs, 64-bit accumulation, arithmetic truncation, output saturation.
// Fractional width is 12; the sign bit is included in the four integer bits.
module mac_q12 #(parameter integer F = 7) (
    input wire [F*16-1:0] x,
    input wire [F*16-1:0] weights,
    output reg signed [15:0] y
);
    integer i;
    reg signed [31:0] product;
    reg signed [63:0] total, shifted;
    always @* begin
        total = 0;
        product = 0;
        for (i = 0; i < F; i = i + 1) begin
            product = $signed(x[i*16 +: 16]) * $signed(weights[i*16 +: 16]);
            total = total + {{32{product[31]}}, product};
        end
        shifted = total >>> 12;
        if (shifted > 64'sd32767) y = 16'sh7fff;
        else if (shifted < -64'sd32768) y = 16'sh8000;
        else y = shifted[15:0];
    end
endmodule
