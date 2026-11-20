/* Standalone Cortex-A9 application. Research replay only, not a medical device. */
#include "xparameters.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xil_exception.h"
#include "xaxidma.h"
#include "xuartps.h"
#include "xscugic.h"
#include "xiltimer.h"
#include "protocol.h"
#include "preprocess.h"
#include "model_data.h"
#include <string.h>
#include <math.h>
#define CNN 0x43c00000u
#define DMA 0x40400000u
#define UART 0xe0001000u /* ZedBoard USB UART1, established by board preset */
#define UART_IRQ 82u
#define RX_SIZE 8192u
static XAxiDma dma;
static XUartPs uart;
static XScuGic gic;
static volatile unsigned rx_write,rx_read,rx_fault;
static uint8_t rx_bytes[RX_SIZE];
static uint8_t packet[24+ECG_MAX_PAYLOAD];
static unsigned packet_bytes;
static double history[5000][2],snapshot[5000][2];
static unsigned history_pos,history_count,hop;
static uint64_t next_sample;
static int have_sequence,inflight;
static uint32_t missed_hops,invalid_windows,gaps,uart_faults,job_id;
static uint32_t tx_window[2500] __attribute__((aligned(64)));
static uint32_t result[32] __attribute__((aligned(64)));
static XTime dma_start;
static uint64_t active_sequence;
static inline void barrier(void){__asm__ volatile("dmb sy" ::: "memory");}
static uint32_t reg(unsigned a){return Xil_In32(CNN+a);}
static void wr(unsigned a,uint32_t v){Xil_Out32(CNN+a,v);}
static void send_packet(uint8_t type,const void *payload,uint16_t size,uint64_t seq,uint32_t id){
 uint8_t header[24];ecg_header(header,type,size,seq,id,payload);
 /* TX only; RX IRQ remains enabled throughout. No printf on the framed UART. */
 for(unsigned i=0;i<24;i++)XUartPs_SendByte(UART,header[i]);
 for(unsigned i=0;i<size;i++)XUartPs_SendByte(UART,((const uint8_t*)payload)[i]);
}
static void status(void){uint32_t s[6]={ECG_MODEL_ID,missed_hops,invalid_windows,gaps,uart_faults,reg(0x1c)};send_packet(ECG_STATUS,s,sizeof(s),next_sample,job_id);}
static void error(uint32_t code){send_packet(ECG_ERROR,&code,4,next_sample,job_id);}
static void clear_history(void){history_pos=0;history_count=0;hop=0;have_sequence=0;}
static void uart_isr(void *unused){
 (void)unused;
 uint32_t flags=XUartPs_ReadReg(UART,XUARTPS_ISR_OFFSET);
 if(flags&(XUARTPS_IXR_OVER|XUARTPS_IXR_PARITY|XUARTPS_IXR_FRAMING))rx_fault=1;
 while(!(XUartPs_ReadReg(UART,XUARTPS_SR_OFFSET)&XUARTPS_SR_RXEMPTY)){
  uint8_t b=(uint8_t)XUartPs_ReadReg(UART,XUARTPS_FIFO_OFFSET);
  unsigned next=(rx_write+1)&(RX_SIZE-1);
  if(next==rx_read)rx_fault=1;
  else{rx_bytes[rx_write]=b;barrier();rx_write=next;}
 }
 XUartPs_WriteReg(UART,XUARTPS_ISR_OFFSET,flags);
}
static int init_uart(void){
#ifdef SDT
 XUartPs_Config *uc=XUartPs_LookupConfig(UART);
 XScuGic_Config *gc=XScuGic_LookupConfig(XPAR_XSCUGIC_0_BASEADDR);
#else
 XUartPs_Config *uc=XUartPs_LookupConfig(XPAR_XUARTPS_0_DEVICE_ID);
 XScuGic_Config *gc=XScuGic_LookupConfig(XPAR_SCUGIC_SINGLE_DEVICE_ID);
#endif
 if(!uc||!gc||uc->BaseAddress!=UART)return -1;
 if(XUartPs_CfgInitialize(&uart,uc,uc->BaseAddress)!=XST_SUCCESS)return -1;
 if(XUartPs_SetBaudRate(&uart,115200)!=XST_SUCCESS)return -1;
 XUartPs_SetOperMode(&uart,XUARTPS_OPER_MODE_NORMAL);
 XUartPs_SetFifoThreshold(&uart,16);XUartPs_SetRecvTimeout(&uart,8);
 if(XScuGic_CfgInitialize(&gic,gc,gc->CpuBaseAddress)!=XST_SUCCESS)return -1;
 XScuGic_SetPriorityTriggerType(&gic,UART_IRQ,0xa0,1);
 if(XScuGic_Connect(&gic,UART_IRQ,uart_isr,0)!=XST_SUCCESS)return -1;
 Xil_ExceptionInit();Xil_ExceptionRegisterHandler(XIL_EXCEPTION_ID_INT,(Xil_ExceptionHandler)XScuGic_InterruptHandler,&gic);
 XScuGic_Enable(&gic,UART_IRQ);
 XUartPs_SetInterruptMask(&uart,XUARTPS_IXR_RXOVR|XUARTPS_IXR_RXFULL|XUARTPS_IXR_TOUT|XUARTPS_IXR_OVER|XUARTPS_IXR_PARITY|XUARTPS_IXR_FRAMING);
 Xil_ExceptionEnable();return 0;
}
static int init_dma(void){
#ifdef SDT
 XAxiDma_Config *c=XAxiDma_LookupConfig(DMA);
#else
 XAxiDma_Config *c=XAxiDma_LookupConfig(XPAR_AXIDMA_0_DEVICE_ID);
#endif
 if(!c||c->BaseAddr!=DMA||XAxiDma_CfgInitialize(&dma,c)!=XST_SUCCESS||XAxiDma_HasSg(&dma))return -1;
 XAxiDma_IntrDisable(&dma,XAXIDMA_IRQ_ALL_MASK,XAXIDMA_DMA_TO_DEVICE);
 XAxiDma_IntrDisable(&dma,XAXIDMA_IRQ_ALL_MASK,XAXIDMA_DEVICE_TO_DMA);return 0;
}
static void recover_dma(void){
 wr(0,8);XAxiDma_Reset(&dma);
 unsigned timeout=1000000;while(!XAxiDma_ResetIsDone(&dma)&&--timeout){}
 inflight=0;if(!timeout)error(7);clear_history();
}
static int launch(uint64_t sequence){
 if(inflight||!(reg(4)&4)){missed_hops++;return -1;}
 Xil_DCacheFlushRange((UINTPTR)tx_window,10000);
 Xil_DCacheFlushRange((UINTPTR)result,sizeof(result));
 if(XAxiDma_SimpleTransfer(&dma,(UINTPTR)result,84,XAXIDMA_DEVICE_TO_DMA)!=XST_SUCCESS){error(3);recover_dma();return -1;}
 wr(0x20,++job_id);wr(0x24,(uint32_t)sequence);wr(0x28,(uint32_t)(sequence>>32));wr(0,1);
 if(XAxiDma_SimpleTransfer(&dma,(UINTPTR)tx_window,10000,XAXIDMA_DMA_TO_DEVICE)!=XST_SUCCESS){error(4);recover_dma();return -1;}
 active_sequence=sequence;XTime_GetTime(&dma_start);inflight=1;return 0;
}
static void poll_dma(void){
 if(!inflight)return;
 uint32_t mm2s=XAxiDma_ReadReg(dma.RegBase,XAXIDMA_TX_OFFSET+XAXIDMA_SR_OFFSET);
 uint32_t s2mm=XAxiDma_ReadReg(dma.RegBase,XAXIDMA_RX_OFFSET+XAXIDMA_SR_OFFSET);
 if((mm2s|s2mm)&XAXIDMA_ERR_ALL_MASK){error(5);recover_dma();return;}
 if(!XAxiDma_Busy(&dma,XAXIDMA_DEVICE_TO_DMA)&&!XAxiDma_Busy(&dma,XAXIDMA_DMA_TO_DEVICE)){
  Xil_DCacheInvalidateRange((UINTPTR)result,sizeof(result));inflight=0;
  if(result[0]!=0x52474345||result[1]!=job_id||result[4]!=ECG_MODEL_ID){error(6);recover_dma();return;}
  send_packet(ECG_RESULT,result,84,active_sequence,job_id);
 }else{
  XTime now;XTime_GetTime(&now);if(now-dma_start>COUNTS_PER_SECOND){error(2);recover_dma();}
 }
}
static void sample(double ii,double i,uint64_t seq){
 if(!isfinite(ii)||!isfinite(i)){invalid_windows++;clear_history();return;}
 if(have_sequence&&seq!=next_sample){gaps++;clear_history();}
 have_sequence=1;next_sample=seq+1;
 history[history_pos][0]=ii;history[history_pos][1]=i;history_pos=(history_pos+1)%5000;
 if(history_count<5000){history_count++;if(history_count<5000)return;hop=500;}
 else hop++;
 if(hop<500)return;
 hop=0;
 if(inflight){missed_hops++;return;}
 for(unsigned j=0;j<5000;j++)memcpy(snapshot[j],history[(history_pos+j)%5000],16);
 if(ecg_preprocess(snapshot,tx_window)){invalid_windows++;return;}
 launch(seq);
}
static void dispatch(void){
 uint8_t type=packet[5];unsigned n=ecg_u16(packet+6);uint64_t seq=ecg_u64(packet+8);
 if(type==ECG_HELLO&&n==0){clear_history();status();}
 else if(type==ECG_RAW&&n&&n%16==0&&n<=400){
  for(unsigned j=0;j<n/16;j++){double v[2];memcpy(v,packet+24+j*16,16);sample(v[0],v[1],seq+j);}
  if(next_sample%5000==0)status();
 }else if(type==ECG_WINDOW&&n==10000){
  if(inflight){error(8);return;}memcpy(tx_window,packet+24,10000);launch(seq);
 }else error(9);
}
static void byte(uint8_t b){
 static const uint8_t magic[4]={'E','C','G','1'};
 if(packet_bytes<4&&b!=magic[packet_bytes]){packet_bytes=b=='E'?1:0;if(packet_bytes)packet[0]=b;return;}
 packet[packet_bytes++]=b;
 if(packet_bytes==24&&(packet[4]!=1||ecg_u16(packet+6)>ECG_MAX_PAYLOAD)){packet_bytes=0;clear_history();error(10);return;}
 if(packet_bytes>=24&&packet_bytes==24u+ecg_u16(packet+6)){
  if(ecg_validate(packet,packet_bytes))dispatch();else{clear_history();gaps++;error(11);}
  packet_bytes=0;
 }
}
int main(void){
 if(init_uart())return 1;
 if(init_dma()){error(12);return 1;}
 if(reg(8)!=0x10000){error(13);return 1;}
 wr(0,2);wr(0x10,ECG_MODEL_CRC);
 for(unsigned i=0;i<12288;i++)wr(i<8192?0x10000+i*4:0x20000+(i-8192)*4,ecg_model[i]);
 wr(0,4);
 if(!(reg(4)&1)||reg(0xc)!=ECG_MODEL_ID){error(14);return 1;}
 for(;;){
  if(rx_fault){Xil_ExceptionDisable();rx_read=rx_write;rx_fault=0;Xil_ExceptionEnable();uart_faults++;packet_bytes=0;clear_history();error(15);}
  for(unsigned budget=0;budget<64&&rx_read!=rx_write;budget++){
   uint8_t b=rx_bytes[rx_read];barrier();rx_read=(rx_read+1)&(RX_SIZE-1);byte(b);
  }
  poll_dma();
 }
}
