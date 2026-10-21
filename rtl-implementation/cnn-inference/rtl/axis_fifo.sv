module axis_fifo #(parameter integer DEPTH=512)(
    input wire clk, input wire resetn,
    input wire [31:0] s_data, input wire [3:0] s_keep,
    input wire s_last, input wire s_valid, output wire s_ready,
    output wire [31:0] m_data, output wire [3:0] m_keep,
    output wire m_last, output wire m_valid, input wire m_ready
);
    localparam integer AW=$clog2(DEPTH);
    logic [36:0] mem[0:DEPTH-1];
    logic [AW-1:0] rd,wr;
    logic [AW:0] count;
    wire push=s_valid&&s_ready, pop=m_valid&&m_ready;
    assign s_ready=int'(count)<DEPTH;
    assign m_valid=count!=0;
    assign {m_last,m_keep,m_data}=mem[rd];
    always_ff @(posedge clk) begin
        if(!resetn) begin rd<=0;wr<=0;count<=0;end
        else begin
            if(push) begin mem[wr]<={s_last,s_keep,s_data};wr<=wr+1'b1;end
            if(pop) rd<=rd+1'b1;
            case({push,pop}) 2'b10:count<=count+1'b1;2'b01:count<=count-1'b1;default:;endcase
        end
    end
endmodule
