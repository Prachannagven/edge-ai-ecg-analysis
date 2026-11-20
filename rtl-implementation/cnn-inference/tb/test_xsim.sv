`timescale 1ns/1ps
module test_xsim;
  reg aclk=0; always #5 aclk=~aclk;
  reg aresetn=0;
  reg [17:0] s_axi_awaddr=0,s_axi_araddr=0;
  reg [2:0] s_axi_awprot=0,s_axi_arprot=0;
  reg s_axi_awvalid=0,s_axi_wvalid=0,s_axi_bready=0,s_axi_arvalid=0,s_axi_rready=0;
  wire s_axi_awready,s_axi_wready,s_axi_bvalid,s_axi_arready,s_axi_rvalid;
  wire [1:0] s_axi_bresp,s_axi_rresp;
  reg [31:0] s_axi_wdata=0,s_axis_tdata=0;
  reg [3:0] s_axi_wstrb=15,s_axis_tkeep=15;
  wire [31:0] s_axi_rdata,m_axis_tdata;
  reg s_axis_tvalid=0,s_axis_tlast=0,m_axis_tready=0;
  wire s_axis_tready,m_axis_tvalid,m_axis_tlast,irq;
  wire [3:0] m_axis_tkeep;
  cnn_inference_ip dut(.*);
  reg [31:0] image[0:12287],samples[0:2499],expected[0:12];
  reg [31:0] crc=32'hffffffff;
  integer i,b,k,n,beat,result_file,latency_file,heart_rate_file;
  string fixtures,file_name;
  task automatic write_word(input [17:0] address,input [31:0] value);
    begin
      @(negedge aclk);s_axi_awaddr=address;s_axi_wdata=value;
      s_axi_awvalid=1;s_axi_wvalid=1;
      fork
        begin do @(posedge aclk); while(!s_axi_awready); @(negedge aclk);s_axi_awvalid=0;end
        begin do @(posedge aclk); while(!s_axi_wready); @(negedge aclk);s_axi_wvalid=0;end
      join
      wait(s_axi_bvalid);if(s_axi_bresp!==0)$fatal(1,"AXI write error at %h",address);
      @(negedge aclk);s_axi_bready=1;@(negedge aclk);s_axi_bready=0;
    end
  endtask
  initial begin #600000000;$fatal(1,"Simulation timeout");end
  initial begin
    if(!$value$plusargs("FIXTURES=%s",fixtures))$fatal(1,"FIXTURES required");
    $readmemh({fixtures,"/model.hex"},image);
    for(i=0;i<12288;i=i+1)for(b=0;b<4;b=b+1)begin
      crc=crc^((image[i]>>(8*b))&255);
      for(k=0;k<8;k=k+1)crc=crc[0]?(crc>>1)^32'hedb88320:crc>>1;
    end
    crc=~crc;
    result_file=$fopen("rtl_logits.csv","w");
    $fdisplay(result_file,"fixture,logit,rtl_code");
    latency_file=$fopen("rtl_latency.csv","w");
    $fdisplay(latency_file,"fixture,inference_cycles");
    heart_rate_file=$fopen("rtl_heart_rate.csv","w");
    $fdisplay(heart_rate_file,"fixture,valid,bpm");
    repeat(8)@(negedge aclk);aresetn=1;
    write_word(0,2);write_word('h10,crc);
    for(i=0;i<12288;i=i+1)
      write_word(i<8192?'h10000+i*4:'h20000+(i-8192)*4,image[i]);
    write_word(0,4);
    for(n=0;n<3;n=n+1)begin
      file_name=$sformatf("%s/input_%0d.hex",fixtures,n);$readmemh(file_name,samples);
      file_name=$sformatf("%s/expected_%0d.hex",fixtures,n);$readmemh(file_name,expected);
      write_word('h20,100+n);write_word('h24,4999+n*500);write_word(0,1);
      for(i=0;i<2500;i=i+1)begin
        @(negedge aclk);s_axis_tvalid=1;s_axis_tdata=samples[i];s_axis_tlast=(i==2499);
        do @(posedge aclk);while(!s_axis_tready);
      end
      @(negedge aclk);s_axis_tvalid=0;s_axis_tlast=0;
      beat=0;m_axis_tready=1;
      while(beat<21)begin
        @(posedge aclk);
        if(m_axis_tvalid)begin
          if(m_axis_tkeep!==15 || m_axis_tlast!==(beat==20))$fatal(1,"AXIS framing");
          if(beat==1 && m_axis_tdata!==100+n)$fatal(1,"Job ID mismatch");
          if(beat>=7 && beat<20 && m_axis_tdata!==expected[beat-7])
            $fatal(1,"fixture %0d logit %0d got %h expected %h",n,beat-7,m_axis_tdata,expected[beat-7]);
          if(beat>=7 && beat<20)$fdisplay(result_file,"%0d,%0d,%0d",n,beat-7,$signed(m_axis_tdata));
          if(beat==6)$fdisplay(latency_file,"%0d,%0d",n,m_axis_tdata);
          if(beat==20)begin
            if (^m_axis_tdata === 1'bx)$fatal(1,"heart-rate output contains X");
            if (m_axis_tdata[31:17]!==0)$fatal(1,"heart-rate reserved bits are nonzero");
            if (m_axis_tdata[16] &&
                (m_axis_tdata[15:0]<30 || m_axis_tdata[15:0]>240))
              $fatal(1,"heart-rate BPM out of range");
            $fdisplay(heart_rate_file,"%0d,%0d,%0d",n,m_axis_tdata[16],m_axis_tdata[15:0]);
          end
          beat=beat+1;
        end
      end
      @(negedge aclk);m_axis_tready=0;
      $display("PASS XSim QAT fixture %0d: 13 exact logits",n);
    end
    // End-to-end QRS tap: ten synthetic beats at 250 Hz, 250 samples apart.
    // Use a sequence discontinuity to start a clean QRS stream.
    for(i=0;i<2500;i=i+1)begin
      samples[i]=0;
      case(i%250)
        11:samples[i]=32'd120;
        12:samples[i]=32'd600;
        13:samples[i]=32'd1500;
        14:samples[i]=32'd700;
        15:samples[i]=32'hff4c;
        default:;
      endcase
    end
    write_word('h20,200);write_word('h24,10999);write_word(0,1);
    for(i=0;i<2500;i=i+1)begin
      @(negedge aclk);s_axis_tvalid=1;s_axis_tdata=samples[i];s_axis_tlast=(i==2499);
      do @(posedge aclk);while(!s_axis_tready);
    end
    @(negedge aclk);s_axis_tvalid=0;s_axis_tlast=0;
    beat=0;m_axis_tready=1;
    while(beat<21)begin
      @(posedge aclk);
      if(m_axis_tvalid)begin
        if(m_axis_tkeep!==15 || m_axis_tlast!==(beat==20))$fatal(1,"QRS framing");
        if(beat==1 && m_axis_tdata!==200)$fatal(1,"QRS job ID mismatch");
        if(beat==20)begin
          if(!m_axis_tdata[16])$fatal(1,"QRS heart rate was not marked valid");
          if(m_axis_tdata[15:0]<58 || m_axis_tdata[15:0]>62)
            $fatal(1,"Expected 60 BPM within tolerance, got %0d",m_axis_tdata[15:0]);
          $fdisplay(heart_rate_file,"synthetic,%0d,%0d",m_axis_tdata[16],m_axis_tdata[15:0]);
          $display("PASS integrated QRS: %0d BPM",m_axis_tdata[15:0]);
        end
        beat=beat+1;
      end
    end
    @(negedge aclk);m_axis_tready=0;
    $fclose(result_file);
    $fclose(latency_file);
    $fclose(heart_rate_file);
    $display("PASS XSim QAT regression");$finish;
  end
endmodule
