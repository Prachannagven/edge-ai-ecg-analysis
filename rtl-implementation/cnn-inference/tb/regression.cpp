#include "Vcnn_inference_ip.h"
#include "verilated.h"
#include <vector>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cstdint>
Vcnn_inference_ip d;
uint64_t cycles=0;
std::vector<uint32_t> expected_writes;
size_t write_index=0;
bool monitor=false;
void require(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
void tick(){d.aclk=0;d.eval();
 if(monitor&&d.dbg_valid){
  for(int i=0;i<(d.dbg_pool?2:1);i++){
   auto actual=i?d.dbg_data2:d.dbg_data;
   if(write_index>=expected_writes.size()||actual!=expected_writes[write_index]){
    std::cerr<<"tensor write mismatch at "<<write_index<<" actual="<<int32_t(actual)<<"\n";
    throw std::runtime_error("intermediate tensor mismatch");
   }
   write_index++;
  }
 }
 d.aclk=1;d.eval();++cycles;d.aclk=0;d.eval();}
void write(uint32_t a,uint32_t v,int skew=0,int response=0){
 d.s_axi_awaddr=a;d.s_axi_wdata=v;d.s_axi_wstrb=15;d.s_axi_bready=0;
 bool aw=false,w=false;
 for(int n=0;!aw||!w;n++){
  require(n<100,"write handshake timeout");d.s_axi_awvalid=!aw;d.s_axi_wvalid=!w&&n>=skew;d.eval();
  bool aa=d.s_axi_awvalid&&d.s_axi_awready,ww=d.s_axi_wvalid&&d.s_axi_wready;tick();aw|=aa;w|=ww;
 }
 d.s_axi_awvalid=0;d.s_axi_wvalid=0;d.eval();
 for(int n=0;!d.s_axi_bvalid;n++){require(n<100,"BRESP timeout");tick();}
 require(d.s_axi_bresp==response,"unexpected BRESP");d.s_axi_bready=1;tick();d.s_axi_bready=0;
}
uint32_t read(uint32_t a){
 d.s_axi_araddr=a;d.s_axi_arvalid=1;d.s_axi_rready=0;d.eval();
 for(int n=0;!d.s_axi_arready;n++){require(n<100,"AR timeout");tick();}
 tick();d.s_axi_arvalid=0;
 for(int n=0;!d.s_axi_rvalid;n++){require(n<100,"R timeout");tick();}
 require(!d.s_axi_rresp,"RRESP error");auto v=d.s_axi_rdata;d.s_axi_rready=1;tick();d.s_axi_rready=0;return v;
}
std::vector<uint32_t> hex(const std::string& p){std::ifstream f(p);require(bool(f),"missing fixture");std::vector<uint32_t> v;uint32_t n;while(f>>std::hex>>n)v.push_back(n);return v;}
uint32_t crc(const std::vector<uint32_t>& words){uint32_t c=~0u;for(auto w:words)for(int b=0;b<4;b++){c^=(w>>(8*b))&255;for(int i=0;i<8;i++)c=(c>>1)^((c&1)?0xedb88320u:0);}return ~c;}
void send(const std::vector<uint32_t>& x,bool gaps=true,bool last=true,int keep=15){
 d.s_axis_tkeep=keep;
 for(size_t i=0;i<x.size();i++){
  d.s_axis_tdata=x[i];d.s_axis_tlast=last&&i==x.size()-1;d.s_axis_tvalid=1;d.eval();
  for(int n=0;!d.s_axis_tready;n++){require(n<100000,"input blocked");tick();}
  tick();d.s_axis_tvalid=0;if(gaps&&i%17==0)tick();
 }
 d.s_axis_tlast=0;d.eval();
}
std::vector<uint32_t> receive(){
 for(int n=0;!d.m_axis_tvalid;n++){require(n<5000000,"inference timeout");tick();}
 auto held=d.m_axis_tdata;for(int n=0;n<20;n++){tick();require(d.m_axis_tvalid&&d.m_axis_tdata==held,"backpressure instability");}
 std::vector<uint32_t> r;d.m_axis_tready=1;
 for(int n=0;n<1000&&r.size()<21;n++){
  if(d.m_axis_tvalid&&d.m_axis_tready){require(d.m_axis_tkeep==15,"output keep");require(bool(d.m_axis_tlast)==(r.size()==20),"output last");r.push_back(d.m_axis_tdata);}
  tick();d.m_axis_tready=(n%7)!=0; // deterministic sink stalls
 }
 d.m_axis_tready=0;require(r.size()==21,"short result");return r;
}
int main(int argc,char**argv){try{
 require(argc==2,"usage: regression fixture_directory");std::string path=argv[1];
 d.aresetn=0;for(int n=0;n<8;n++)tick();d.aresetn=1;tick();
 write(0,1,3,2);require(!(read(4)&1),"unloaded model accepted");
 write(0,2);write(0x10004,123,0,2);require(read(0x1c)!=0,"load-order not checked");
 auto model=hex(path+"/model.hex");require(model.size()==12288,"image size");
 write(0,2);write(0x10,crc(model),3);
 for(size_t i=0;i<model.size();i++)write(i<8192?0x10000+i*4:0x20000+(i-8192)*4,model[i]);
 require(read(0x14)==crc(model),"CRC differs");
 write(0x10,crc(model)^1);write(0,4,0,2);require(!(read(4)&1),"bad CRC enabled inference");
 write(0x10,crc(model));write(0,4);require(read(4)&1,"commit failed");write(0x1c,~0u);
 for(int n=0;std::ifstream(path+"/expected_"+std::to_string(n)+".hex").good();n++){
  auto x=hex(path+"/input_"+std::to_string(n)+".hex");auto expected=hex(path+"/expected_"+std::to_string(n)+".hex");
  expected_writes=hex(path+"/writes_"+std::to_string(n)+".hex");write_index=0;monitor=true;
  write(0x20,100+n);write(0x24,5000+n*500);write(0,1,n);send(x);auto r=receive();
  require(r[0]==0x52474345&&r[1]==uint32_t(100+n),"result identity");require(r[5]&1,"valid missing");
  for(size_t j=0;j<13;j++)if(r[j+7]!=expected[j]){std::cerr<<"fixture "<<n<<" logit "<<j<<": "<<int32_t(r[j+7])<<" != "<<int32_t(expected[j])<<"\n";throw std::runtime_error("integer mismatch");}
  require((r[20]&0xfffe0000u)==0,"heart-rate reserved bits");
  if(r[20]&(1u<<16))require((r[20]&0xffffu)>=30&&(r[20]&0xffffu)<=240,"heart-rate range");
  require(write_index==expected_writes.size(),"missing tensor writes");monitor=false;
  std::cout<<"PASS fixture "<<n<<" 13 exact logits and "<<write_index<<" exact tensor writes; HR=";
  if(r[20]&(1u<<16))std::cout<<(r[20]&0xffffu)<<" BPM";else std::cout<<"not available";
  std::cout<<"; inference cycles="<<r[6]<<"\n";
 }
 write(0,1);send({0,0,0});auto bad=receive();require(bad[5]==4,"malformed frame not rejected");
 write(0,1);send(std::vector<uint32_t>(2501,0));require(receive()[5]==4,"long frame not rejected");
 write(0,1);send(std::vector<uint32_t>(2500,0),false,true,3);require(receive()[5]==4,"bad keep not rejected");
 write(0,1);send(std::vector<uint32_t>(2500,0x8000));require(receive()[5]==4,"out-of-contract -32768 not rejected");
 write(0,1);send(std::vector<uint32_t>(100,0),false,false);write(0,8);require(read(4)&1,"soft reset lost model");
 write(0,1);send(hex(path+"/input_0.hex"));for(int i=0;i<100;i++)tick();write(0,8);require(!d.m_axis_tvalid,"reset emitted stale result");
 for(int i=0;i<2;i++){write(0x20,200+i);write(0,1);send(hex(path+"/input_"+std::to_string(i)+".hex"));}
 for(int i=0;i<2;i++){
  auto r=receive();require(r[1]==uint32_t(200+i),"double-buffer identity/order");auto expected=hex(path+"/expected_"+std::to_string(i)+".hex");
  for(int j=0;j<13;j++)require(r[j+7]==expected[j],"double-buffer mismatch");
 }
 auto zero=hex(path+"/input_1.hex");int queue_received=0;
 auto receive_queue_result=[&](){
  auto r=receive();require(r[1]==uint32_t(300+queue_received),"queue wrap reordered jobs");
  queue_received++;
 };
 auto wait_for_input_bank=[&](){
  for(int n=0;!(read(4)&4);n++){
   require(n<1000000,"input bank did not become available");
   // A full result queue stops the engine from freeing ready input banks.
   // Drain one completed result to release backpressure, preserving order.
   receive_queue_result();
  }
 };
 for(int i=0;i<6;i++){
  wait_for_input_bank();write(0x20,300+i);write(0,1);send(zero,false);
 }
 wait_for_input_bank();write(0x20,306);write(0,1);send(zero,false);
 while(queue_received<7)receive_queue_result();
 // Replace model metadata and a padding weight byte without changing the bitstream.
 auto replacement=model;replacement[8192+9]^=0x100;replacement[8192+8]=0x7fffffff;replacement[8191]^=1;
 write(0,2);write(0x10,crc(replacement));
 for(size_t i=0;i<replacement.size();i++)write(i<8192?0x10000+i*4:0x20000+(i-8192)*4,replacement[i]);
 write(0,4);write(0,1);send(hex(path+"/input_1.hex"));auto replaced=receive();
 require(replaced[4]==replacement[8192+9]&&replaced[5]==1,"compatible replacement failed");
 std::cout<<"PASS AXI-Lite skew, loader order/CRC, stream gaps/stalls, malformed frames, reset mid-receive/compute, double buffering, full result queue/wrap ordering, model replacement; cycles="<<cycles<<"\n";
 }catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<" at cycle "<<cycles<<"\n";return 1;}return 0;}
