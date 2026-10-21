module cnn_inference_core(
    input wire clk, input wire resetn, input wire model_valid,
    input wire [31:0] model_id, input wire signed [31:0] threshold,
    input wire weight_we, input wire param_we, input wire [12:0] cfg_addr, input wire [31:0] cfg_data,
    input wire job_valid, output wire job_ready, input wire [31:0] job_id, input wire [63:0] job_sequence,
    input wire [31:0] s_data, input wire [3:0] s_keep, input wire s_last, input wire s_valid,
    output wire s_ready, output wire receiving,
    output wire [31:0] m_data, output wire [3:0] m_keep, output wire m_last,
    output wire m_valid, input wire m_ready,
    output wire busy, output wire result_present, output logic frame_error,
    output logic [31:0] total_results, output logic [31:0] last_cycles
`ifdef CNN_SIM
    ,output wire dbg_valid,output wire dbg_pool,output wire [31:0] dbg_data,output wire [31:0] dbg_data2
`endif
);
    import cnn_config_pkg::*;
    typedef enum logic [4:0] {IDLE,FETCH,MAC,P0,P1,P2,P3,P4,MULT,ROUND,STORE,
                             POOL_READ,POOL_ACC,POOL_STORE,EMIT} state_t;
    state_t state;
    // RAMs are deliberately not reset; reset clears ownership and validity only.
    (* ram_style="block" *) logic [31:0] weights[0:7][0:1023];
    (* ram_style="block" *) logic [31:0] parameters[0:4095];
    (* ram_style="block" *) logic signed [15:0] act0[0:7][0:4095];
    (* ram_style="block" *) logic signed [15:0] act1[0:7][0:4095];
    (* ram_style="block" *) logic [31:0] input_mem[0:1][0:2499];
    logic signed [15:0] pool_mem[0:127], hidden_mem[0:31];
    logic [31:0] wq[0:7], iq[0:1], pq;
    logic signed [15:0] aq0[0:7], aq1[0:7], feature_q;
    logic signed [47:0] accum[0:7], bias_reg, biased_acc;
    logic signed [31:0] multiplier;
    logic [5:0] shift_reg;
    logic signed [79:0] product, rounded;
    logic signed [31:0] type_logits[0:11], binary_logit;
    logic [1:0] bank_state[0:1]; // 0 free, 1 receiving, 2 ready, 3 computing
    logic [31:0] bank_id[0:1];
    logic [63:0] bank_seq[0:1];
    logic [31:0] bank_ticket[0:1],accept_ticket;
    logic bank_bad[0:1];
    logic rx_active, rx_bank, rx_bad, work_bank, invalid_job;
    logic [11:0] rx_count;
    logic [2:0] layer, rq_lane;
    logic [3:0] group_index;
    logic [10:0] time_index;
    logic [7:0] k_index;
    logic [5:0] pool_channel;
    logic [6:0] pool_time;
    logic signed [31:0] pool_sum;
    logic signed [15:0] pool_max;
    logic [31:0] cycle_count;
    logic [31:0] result_mem[0:3][0:19];
    logic [1:0] result_rd,result_wr;
    logic [2:0] result_count;
    logic [4:0] result_beat;
    integer ic,kt,source_time,read_row,write_row,wrow,param_row,output_channel;
    logic pad_ok;
    logic signed [15:0] activation;
    wire push_result=state==EMIT;
    wire pop_result=m_valid&&m_ready&&m_last;
    wire bad_beat=s_keep!=15||s_data[15:0]==16'h8000||s_data[31:16]==16'h8000;
    // Preserve submission order even when the result queue fills and both
    // input banks become ready. At most two tickets are outstanding.
    wire choose_bank=(bank_state[0]!=2) ? 1'b1 : (bank_state[1]!=2) ? 1'b0 :
        ($signed(bank_ticket[0]-bank_ticket[1])<0 ? 1'b0:1'b1);
    assign busy=(state!=IDLE)||(bank_state[0]!=0)||(bank_state[1]!=0);
    assign job_ready=model_valid&&!rx_active&&((bank_state[0]==0)||(bank_state[1]==0));
    assign receiving=rx_active;
    assign s_ready=rx_active&&model_valid;
    assign m_valid=result_count!=0;
    assign result_present=m_valid;
    assign m_data=result_mem[result_rd][result_beat];
    assign m_keep=4'hf;
    assign m_last=result_beat==19;
`ifdef CNN_SIM
    assign dbg_valid=state==STORE||state==POOL_STORE;
    assign dbg_pool=state==POOL_STORE;
    assign dbg_data=state==POOL_STORE ? 32'((pool_sum+39)/79) : layer<6 ?
        (rounded<0 ? 32'd0 : rounded>32767 ? 32'd32767 : {16'd0,rounded[15:0]}) :
        (rounded>2147483647 ? 32'h7fffffff : rounded< -80'sd2147483648 ? 32'h80000000 : rounded[31:0]);
    assign dbg_data2={16'd0,pool_max};
`endif

    always_comb begin
        ic=0;kt=0;
        case(layer)
            0:begin ic=int'(k_index)/9;kt=int'(k_index)%9;end
            1:begin ic=int'(k_index)/7;kt=int'(k_index)%7;end
            2,3:begin ic=int'(k_index)/5;kt=int'(k_index)%5;end
            4:begin ic=int'(k_index)/3;kt=int'(k_index)%3;end
            default:begin ic=int'(k_index);kt=0;end
        endcase
        source_time=2*int'(time_index)+kt-kernel(int'(layer))/2;
        pad_ok=source_time>=0 && source_time<len_in(int'(layer));
        read_row=pad_ok ? (ic/8)*len_in(int'(layer))+source_time : 0;
        if(state==POOL_READ||state==POOL_ACC) read_row=(int'(pool_channel)/8)*79+int'(pool_time);
        write_row=int'(group_index)*len_out(int'(layer))+int'(time_index);
        wrow=weight_base(int'(layer))+int'(group_index)*nch_in(int'(layer))*kernel(int'(layer))+int'(k_index);
        output_channel=int'(group_index)*8+int'(rq_lane);
        param_row=16+(param_base(int'(layer))+output_channel)*4;
        activation=0;
        if(layer==0 && pad_ok) activation=$signed(iq[work_bank][(ic%2)*16 +:16]);
        else if(layer>0 && layer<5 && pad_ok)
            activation=layer[0] ? aq0[ic%8] : aq1[ic%8];
        else if(layer>=5) activation=feature_q;
        biased_acc=accum[rq_lane]+bias_reg;
    end

    // Synchronous reads with explicit bank structure for RAM inference.
    always_ff @(posedge clk) begin
        for(integer b=0;b<8;b=b+1) begin
            if(weight_we && int'(cfg_addr[12:10])==b) weights[b][cfg_addr[9:0]]<=cfg_data;
            if(state==FETCH) wq[b]<=weights[b][wrow/4];
            if(state==FETCH || state==POOL_READ) begin
                aq0[b]<=act0[b][read_row];aq1[b]<=act1[b][read_row];
            end
            if(state==STORE && layer<5 && int'(rq_lane)==b) begin
                if(!layer[0]) act0[b][write_row]<=rounded<0 ? 16'd0 : rounded>32767 ? 16'd32767 : rounded[15:0];
                else act1[b][write_row]<=rounded<0 ? 16'd0 : rounded>32767 ? 16'd32767 : rounded[15:0];
            end
        end
        if(param_we) parameters[cfg_addr[11:0]]<=cfg_data;
        case(state)
            P0:pq<=parameters[param_row]; P1:pq<=parameters[param_row+1];
            P2:pq<=parameters[param_row+2]; P3:pq<=parameters[param_row+3];default:;
        endcase
        for(integer b=0;b<2;b=b+1) begin
            if(s_valid&&s_ready&&int'(rx_bank)==b&&rx_count<2500) input_mem[b][rx_count]<=s_data;
            if(state==FETCH) iq[b]<=input_mem[b][pad_ok ? source_time : 0];
        end
        if(state==FETCH) begin
            if(layer==5) feature_q<=pool_mem[k_index[6:0]];
            else if(layer>=6) feature_q<=hidden_mem[k_index[4:0]];
        end
        if(state==POOL_STORE) begin
            pool_mem[{1'b0,pool_channel}]<=16'((pool_sum+39)/79);
            pool_mem[64+int'(pool_channel)]<=pool_max;
        end
        if(state==STORE&&layer==5)
            hidden_mem[output_channel]<=rounded<0 ? 16'd0 : rounded>32767 ? 16'd32767 : rounded[15:0];
    end

    always_ff @(posedge clk) begin
        if(!resetn) begin
            state<=IDLE;rx_active<=0;rx_bank<=0;rx_bad<=0;rx_count<=0;work_bank<=0;invalid_job<=0;
            layer<=0;group_index<=0;time_index<=0;k_index<=0;rq_lane<=0;
            pool_channel<=0;pool_time<=0;pool_sum<=0;pool_max<=0;
            bias_reg<=0;multiplier<=0;shift_reg<=0;product<=0;rounded<=0;
            cycle_count<=0;last_cycles<=0;frame_error<=0;total_results<=0;
            accept_ticket<=0;bank_ticket[0]<=0;bank_ticket[1]<=0;
            result_rd<=0;result_wr<=0;result_count<=0;result_beat<=0;binary_logit<=0;
            for(integer b=0;b<2;b=b+1) begin bank_state[b]<=0;bank_bad[b]<=0;bank_id[b]<=0;bank_seq[b]<=0;end
            for(integer b=0;b<8;b=b+1) accum[b]<=0;
            for(integer b=0;b<12;b=b+1) type_logits[b]<=0;
        end else begin
            frame_error<=0;
            if(job_valid&&job_ready) begin
                rx_bank<=bank_state[0]==0 ? 0:1;rx_active<=1;rx_count<=0;rx_bad<=0;
                bank_ticket[bank_state[0]==0 ? 0:1]<=accept_ticket;
                accept_ticket<=accept_ticket+1'b1;
                if(bank_state[0]==0) begin bank_state[0]<=1;bank_id[0]<=job_id;bank_seq[0]<=job_sequence;end
                else begin bank_state[1]<=1;bank_id[1]<=job_id;bank_seq[1]<=job_sequence;end
            end
            if(s_valid&&s_ready) begin
                if(bad_beat || rx_count>=2500) rx_bad<=1;
                if(rx_count<2500) rx_count<=rx_count+1'b1;
                if(s_last) begin
                    rx_active<=0;bank_state[rx_bank]<=2;
                    bank_bad[rx_bank]<=rx_bad||bad_beat||(rx_count!=2499);
                end
            end
            case({push_result,pop_result})
                2'b10:result_count<=result_count+1'b1;
                2'b01:result_count<=result_count-1'b1;
                default:;
            endcase
            if(m_valid&&m_ready) begin
                if(m_last) begin result_beat<=0;result_rd<=result_rd+1'b1;end
                else result_beat<=result_beat+1'b1;
            end
            if(state!=IDLE) cycle_count<=cycle_count+1'b1;
            case(state)
                IDLE:if(model_valid && result_count<4 && (bank_state[0]==2 || bank_state[1]==2)) begin
                    work_bank<=choose_bank;
                    invalid_job<=bank_bad[choose_bank];
                    bank_state[choose_bank]<=3;
                    layer<=0;group_index<=0;time_index<=0;k_index<=0;cycle_count<=0;
                    for(integer b=0;b<8;b=b+1) accum[b]<=0;
                    binary_logit<=0;for(integer b=0;b<12;b=b+1) type_logits[b]<=0;
                    state<=bank_bad[choose_bank] ? EMIT:FETCH;
                end
                FETCH:state<=MAC;
                MAC:begin
                    for(integer b=0;b<8;b=b+1)
                        accum[b]<=accum[b]+activation*$signed(wq[b][(wrow%4)*8 +:8]);
                    if(int'(k_index)+1==nch_in(int'(layer))*kernel(int'(layer))) begin rq_lane<=0;state<=P0;end
                    else begin k_index<=k_index+1'b1;state<=FETCH;end
                end
                P0:state<=P1;
                P1:begin bias_reg[31:0]<=pq;state<=P2;end
                P2:begin bias_reg[47:32]<=pq[15:0];state<=P3;end
                P3:begin multiplier<=$signed(pq);state<=P4;end
                P4:begin shift_reg<=pq[5:0];state<=MULT;end
                MULT:begin product<=biased_acc*multiplier;state<=ROUND;end
                ROUND:begin rounded<=round_even(product,shift_reg);state<=STORE;end
                STORE:begin
                    if(layer>=6) begin
                        if(layer==6) type_logits[output_channel]<=rounded>2147483647 ? 32'h7fffffff : rounded< -80'sd2147483648 ? 32'h80000000 : rounded[31:0];
                        else binary_logit<=rounded>2147483647 ? 32'h7fffffff : rounded< -80'sd2147483648 ? 32'h80000000 : rounded[31:0];
                    end
                    if(rq_lane!=7 && output_channel+1<nch_out(int'(layer))) begin rq_lane<=rq_lane+1'b1;state<=P0;end
                    else begin
                        for(integer b=0;b<8;b=b+1) accum[b]<=0;
                        k_index<=0;
                        if(int'(time_index)+1<len_out(int'(layer))) begin time_index<=time_index+1'b1;state<=FETCH;end
                        else if((int'(group_index)+1)*8<nch_out(int'(layer))) begin group_index<=group_index+1'b1;time_index<=0;state<=FETCH;end
                        else begin
                            time_index<=0;group_index<=0;
                            if(layer==4) begin pool_channel<=0;pool_time<=0;pool_sum<=0;pool_max<=0;state<=POOL_READ;end
                            else if(layer==7) state<=EMIT;
                            else begin layer<=layer+1'b1;state<=FETCH;end
                        end
                    end
                end
                POOL_READ:state<=POOL_ACC;
                POOL_ACC:begin
                    pool_sum<=pool_sum+{{16{aq0[pool_channel%8][15]}},aq0[pool_channel%8]};
                    if(aq0[pool_channel%8]>pool_max) pool_max<=aq0[pool_channel%8];
                    if(pool_time==78) state<=POOL_STORE;
                    else begin pool_time<=pool_time+1'b1;state<=POOL_READ;end
                end
                POOL_STORE:begin
                    pool_time<=0;pool_sum<=0;pool_max<=0;
                    if(pool_channel==63) begin layer<=5;state<=FETCH;end
                    else begin pool_channel<=pool_channel+1'b1;state<=POOL_READ;end
                end
                EMIT:begin
                    result_mem[result_wr][0]<=32'h52474345;
                    result_mem[result_wr][1]<=bank_id[work_bank];
                    result_mem[result_wr][2]<=bank_seq[work_bank][31:0];
                    result_mem[result_wr][3]<=bank_seq[work_bank][63:32];
                    result_mem[result_wr][4]<=model_id;
                    result_mem[result_wr][5]<=invalid_job ? 32'd4 : (binary_logit>=threshold ? 32'd3:32'd1);
                    result_mem[result_wr][6]<=cycle_count;
                    result_mem[result_wr][7]<=binary_logit;
                    for(integer b=0;b<12;b=b+1) result_mem[result_wr][b+8]<=type_logits[b];
                    frame_error<=invalid_job;result_wr<=result_wr+1'b1;
                    total_results<=total_results+1'b1;last_cycles<=cycle_count;
                    bank_state[work_bank]<=0;state<=IDLE;
                end
                default:state<=IDLE;
            endcase
        end
    end
endmodule
