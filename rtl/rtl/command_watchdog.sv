// A timeout releases override authority to native control, not an HVAC off command.
module command_watchdog #(parameter integer TIMEOUT_TICKS = 3) (
    input wire clk,
    input wire rst,
    input wire tick,
    input wire frame_valid,
    input wire healthy,
    input wire [7:0] proposed_action,
    output reg [7:0] active_action,
    output reg [31:0] age
);
    always @(posedge clk) begin
        if (rst || !healthy) begin
            active_action <= 0;
            age <= TIMEOUT_TICKS;
        end else if (frame_valid) begin
            active_action <= proposed_action;
            age <= 0;
        end else if (tick) begin
            if (age < TIMEOUT_TICKS) begin
                age <= age + 1;
                if (age + 1 >= TIMEOUT_TICKS)
                    active_action <= 0;
            end else begin
                active_action <= 0;
            end
        end
    end
endmodule
