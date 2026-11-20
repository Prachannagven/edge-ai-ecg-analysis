module cnn_inference_ip(
    input wire aclk, input wire aresetn,
    input wire [17:0] s_axi_awaddr, input wire [2:0] s_axi_awprot,
    input wire s_axi_awvalid, output wire s_axi_awready,
    input wire [31:0] s_axi_wdata, input wire [3:0] s_axi_wstrb,
    input wire s_axi_wvalid, output wire s_axi_wready,
    output logic [1:0] s_axi_bresp, output logic s_axi_bvalid, input wire s_axi_bready,
    input wire [17:0] s_axi_araddr, input wire [2:0] s_axi_arprot,
    input wire s_axi_arvalid, output wire s_axi_arready,
    output logic [31:0] s_axi_rdata, output logic [1:0] s_axi_rresp,
    output logic s_axi_rvalid, input wire s_axi_rready,
    input wire [31:0] s_axis_tdata, input wire [3:0] s_axis_tkeep,
    input wire s_axis_tlast, input wire s_axis_tvalid, output wire s_axis_tready,
    output wire [31:0] m_axis_tdata, output wire [3:0] m_axis_tkeep,
    output wire m_axis_tlast, output wire m_axis_tvalid, input wire m_axis_tready,
    output wire irq
`ifdef CNN_SIM
    ,output wire dbg_valid,output wire dbg_pool,output wire [31:0] dbg_data,output wire [31:0] dbg_data2
`endif
);
    import cnn_config_pkg::*;
    logic aw_hold,w_hold;
    logic [17:0] aw_addr;
    logic [31:0] w_data;
    logic [3:0] w_strb;
    logic model_valid,loading,soft_reset,job_pulse,weight_we,param_we;
    logic [15:0] window_heart_rate_bpm;
    logic window_heart_rate_valid;
    wire qrs_hr_valid;
    wire [15:0] qrs_hr_bpm;
    logic [12:0] cfg_addr;
    logic [31:0] cfg_data,expected_crc,crc_state,load_words,errors,irq_enable;
    logic [31:0] job_id,seq_lo,seq_hi,active_model;
    logic signed [31:0] threshold;
    logic [31:0] header[0:15];
    logic bad_params,ingress_open;
    wire core_ready,core_busy,result_present,core_error,receiving;
    wire [31:0] total_results,last_cycles;
    wire [31:0] fifo_data;
    wire [3:0] fifo_keep;
    wire fifo_last,fifo_valid,fifo_ready,fifo_in_ready;
    wire core_resetn=aresetn&&!soft_reset;
    logic [11:0] frame_sample_index;
    logic [63:0] qrs_window_end_sequence,last_window_end_sequence,last_qrs_sample_sequence;
    logic have_window_end_sequence,have_qrs_sample_sequence;
    wire axis_input_fire=s_axis_tvalid&&s_axis_tready;
    wire [63:0] current_qrs_sample_sequence=qrs_window_end_sequence-
        (64'd4999-({52'd0,frame_sample_index}<<1));
    wire qrs_frame_gap=job_pulse&&have_window_end_sequence&&
        ({seq_hi,seq_lo}!=last_window_end_sequence+64'd500);
    wire qrs_sample_new=axis_input_fire&&
        (!have_qrs_sample_sequence||current_qrs_sample_sequence>last_qrs_sample_sequence);
    wire qrs_sample_gap=qrs_sample_new&&have_qrs_sample_sequence&&
        (current_qrs_sample_sequence!=last_qrs_sample_sequence+64'd2);
    wire qrs_sample_fire=qrs_sample_new&&!qrs_sample_gap&&!qrs_frame_gap;
    assign s_axi_awready=!aw_hold&&!s_axi_bvalid;
    assign s_axi_wready=!w_hold&&!s_axi_bvalid;
    assign s_axi_arready=!s_axi_rvalid;
    assign s_axis_tready=ingress_open&&fifo_in_ready;
    assign irq=(irq_enable[0]&&result_present)||(irq_enable[1]&&(errors!=0));
    // The firmware applies a 127-tap FIR and downsamples 500 Hz raw samples
    // by two. Packed AXI beats therefore represent 250 Hz; low16 is lead II.
    qrs_heart_rate #(.SAMPLE_RATE_HZ(250)) qrs(
        .clk(aclk),.rst(!core_resetn||qrs_frame_gap||qrs_sample_gap),
        .sample_valid(qrs_sample_fire),
        .sample_in($signed(s_axis_tdata[15:0])),
        .qrs_valid(),.qrs_sample_interval(),
        .heart_rate_valid(qrs_hr_valid),.heart_rate_bpm(qrs_hr_bpm)
    );
    always_ff @(posedge aclk) begin
        if(!aresetn) begin
            window_heart_rate_bpm<=0;
            window_heart_rate_valid<=0;
            frame_sample_index<=0;
            qrs_window_end_sequence<=0;
            last_window_end_sequence<=0;
            last_qrs_sample_sequence<=0;
            have_window_end_sequence<=0;
            have_qrs_sample_sequence<=0;
        end else begin
            if(job_pulse) begin
                frame_sample_index<=0;
                qrs_window_end_sequence<={seq_hi,seq_lo};
                last_window_end_sequence<={seq_hi,seq_lo};
                have_window_end_sequence<=1;
            end
            if(axis_input_fire) frame_sample_index<=frame_sample_index+1'b1;
            if(qrs_frame_gap) have_qrs_sample_sequence<=0;
            if(qrs_sample_new) begin
                last_qrs_sample_sequence<=current_qrs_sample_sequence;
                have_qrs_sample_sequence<=1;
            end
            if(qrs_frame_gap||qrs_sample_gap) begin
                window_heart_rate_bpm<=0;
                window_heart_rate_valid<=0;
            end else if(qrs_hr_valid) begin
                window_heart_rate_bpm<=qrs_hr_bpm;
                window_heart_rate_valid<=1;
            end
        end
    end
    axis_fifo ingress(.clk(aclk),.resetn(core_resetn),
        .s_data(s_axis_tdata),.s_keep(s_axis_tkeep),.s_last(s_axis_tlast),
        .s_valid(s_axis_tvalid&&ingress_open),.s_ready(fifo_in_ready),
        .m_data(fifo_data),.m_keep(fifo_keep),.m_last(fifo_last),.m_valid(fifo_valid),.m_ready(fifo_ready));
    cnn_inference_core core(.clk(aclk),.resetn(core_resetn),.model_valid(model_valid),
        .model_id(active_model),.threshold(threshold),.weight_we(weight_we),.param_we(param_we),
        .cfg_addr(cfg_addr),.cfg_data(cfg_data),.job_valid(job_pulse),.job_ready(core_ready),
        .job_id(job_id),.job_sequence({seq_hi,seq_lo}),
        .s_heart_rate_bpm(window_heart_rate_bpm),.s_heart_rate_valid(window_heart_rate_valid),
        .s_data(fifo_data),.s_keep(fifo_keep),.s_last(fifo_last),.s_valid(fifo_valid),.s_ready(fifo_ready),.receiving(receiving),
        .m_data(m_axis_tdata),.m_keep(m_axis_tkeep),.m_last(m_axis_tlast),.m_valid(m_axis_tvalid),.m_ready(m_axis_tready),
        .busy(core_busy),.result_present(result_present),.frame_error(core_error),.total_results(total_results),.last_cycles(last_cycles)
`ifdef CNN_SIM
        ,.dbg_valid(dbg_valid),.dbg_pool(dbg_pool),.dbg_data(dbg_data),.dbg_data2(dbg_data2)
`endif
        );

    always_ff @(posedge aclk) begin
        if(!aresetn) begin
            aw_hold<=0;w_hold<=0;aw_addr<=0;w_data<=0;w_strb<=0;
            s_axi_bvalid<=0;s_axi_bresp<=0;s_axi_rvalid<=0;s_axi_rdata<=0;s_axi_rresp<=0;
            model_valid<=0;loading<=0;soft_reset<=0;job_pulse<=0;weight_we<=0;param_we<=0;
            cfg_addr<=0;cfg_data<=0;expected_crc<=0;crc_state<=32'hffffffff;load_words<=0;errors<=0;
            job_id<=0;seq_lo<=0;seq_hi<=0;active_model<=0;threshold<=-54256;irq_enable<=0;bad_params<=0;ingress_open<=0;
            for(integer i=0;i<16;i=i+1) header[i]<=0;
        end else begin
            soft_reset<=0;job_pulse<=0;weight_we<=0;param_we<=0;
            if(core_error) errors<=errors|32'd4;
            if(soft_reset) ingress_open<=0;
            if(job_pulse&&core_ready) ingress_open<=1;
            if(s_axis_tvalid&&s_axis_tready&&s_axis_tlast) ingress_open<=0;
            if(s_axi_awready&&s_axi_awvalid) begin aw_hold<=1;aw_addr<=s_axi_awaddr;end
            if(s_axi_wready&&s_axi_wvalid) begin w_hold<=1;w_data<=s_axi_wdata;w_strb<=s_axi_wstrb;end
            if(s_axi_bvalid&&s_axi_bready) s_axi_bvalid<=0;
            if(aw_hold&&w_hold&&!s_axi_bvalid) begin
                aw_hold<=0;w_hold<=0;s_axi_bvalid<=1;s_axi_bresp<=0;
                if(w_strb!=15 || aw_addr[1:0]!=0) begin s_axi_bresp<=2;errors<=errors|32'd8;end
                else if(aw_addr>=18'h10000) begin
                    if(!loading || core_busy ||
                        (load_words<8192 && {14'd0,aw_addr}!=32'h10000+(load_words<<2)) ||
                        (load_words>=8192 && load_words<12288 && {14'd0,aw_addr}!=32'h20000+((load_words-8192)<<2)) ||load_words>=12288) begin
                        s_axi_bresp<=2;errors<=errors|32'd2;
                    end else begin
                        crc_state<=crc_word(crc_state,w_data);load_words<=load_words+1;
                        cfg_addr<=load_words<8192 ? 13'(load_words):13'(load_words-8192);cfg_data<=w_data;
                        if(load_words<8192) weight_we<=1;
                        else begin
                            param_we<=1;
                            if(load_words<8208) header[load_words-8192]<=w_data;
                            else if(load_words<9124) begin
                                case((load_words-8208)%4)
                                    1:if(w_data[31:16]!={16{w_data[15]}}) bad_params<=1;
                                    2:if(w_data==0 || w_data[31]) bad_params<=1;
                                    3:if(w_data>63) bad_params<=1;
                                    default:;
                                endcase
                            end
                        end
                    end
                end else case(aw_addr)
                    0:case(w_data)
                        1:if(core_ready&&!loading) job_pulse<=1;else begin s_axi_bresp<=2;errors<=errors|8;end
                        2:if(!core_busy&&!result_present) begin
                            model_valid<=0;loading<=1;crc_state<=32'hffffffff;load_words<=0;bad_params<=0;soft_reset<=1;
                        end else begin s_axi_bresp<=2;errors<=errors|8;end
                        4:if(loading&&load_words==12288&&~crc_state==expected_crc&& !bad_params &&
                            header[0]==32'h314d4345&&header[1]==1&&header[2]==ARCH_ID&&header[3]==32768&&header[4]==16384&&
                            header[5]==2500&&header[6]==32'h00301008&&header[7]==16&&header[11]==8&&header[12]==229) begin
                            model_valid<=1;loading<=0;active_model<=header[9];threshold<=$signed(header[8]);
                        end else begin s_axi_bresp<=2;errors<=errors|1;end
                        8:begin soft_reset<=1;ingress_open<=0;end
                        default:begin s_axi_bresp<=2;errors<=errors|8;end
                    endcase
                    'h10:expected_crc<=w_data;
                    'h1c:errors<=(errors&~w_data)|(core_error ? 4:0);
                    'h20:if(!job_pulse) job_id<=w_data;
                    'h24:if(!job_pulse) seq_lo<=w_data;
                    'h28:if(!job_pulse) seq_hi<=w_data;
                    'h34:irq_enable<=w_data;
                    default:s_axi_bresp<=2;
                endcase
            end
            if(s_axi_rvalid&&s_axi_rready) s_axi_rvalid<=0;
            if(s_axi_arready&&s_axi_arvalid) begin
                s_axi_rvalid<=1;s_axi_rresp<=0;
                case(s_axi_araddr)
                    'h4:s_axi_rdata<={26'd0,(errors!=0),loading,result_present,core_ready,core_busy,model_valid};
                    'h8:s_axi_rdata<=32'h00010000;
                    'hc:s_axi_rdata<=active_model;
                    'h10:s_axi_rdata<=expected_crc;
                    'h14:s_axi_rdata<=~crc_state;
                    'h18:s_axi_rdata<=load_words;
                    'h1c:s_axi_rdata<=errors;
                    'h20:s_axi_rdata<=job_id;
                    'h24:s_axi_rdata<=seq_lo;
                    'h28:s_axi_rdata<=seq_hi;
                    'h2c:s_axi_rdata<=threshold;
                    'h30:s_axi_rdata<=total_results;
                    'h34:s_axi_rdata<=irq_enable;
                    'h38:s_axi_rdata<=last_cycles;
                    default:begin s_axi_rdata<=0;s_axi_rresp<=2;end
                endcase
            end
        end
    end
endmodule
