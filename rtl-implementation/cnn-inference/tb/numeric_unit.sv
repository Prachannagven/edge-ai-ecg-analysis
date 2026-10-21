// Simulation-only wrapper around the exact shared RTL rounding function.
module numeric_unit(input wire signed [47:0] acc,input wire signed [31:0] multiplier,
    input wire [5:0] shift,input wire relu,output wire signed [31:0] result);
    import cnn_config_pkg::*;
    wire signed [79:0] product=acc*multiplier;
    wire signed [79:0] rounded=round_even(product,shift);
    assign result=relu ? (rounded<0 ? 32'd0 : rounded>32767 ? 32'd32767 : {16'd0,rounded[15:0]}) :
        (rounded>2147483647 ? 32'h7fffffff : rounded< -80'sd2147483648 ? 32'h80000000 : rounded[31:0]);
endmodule
