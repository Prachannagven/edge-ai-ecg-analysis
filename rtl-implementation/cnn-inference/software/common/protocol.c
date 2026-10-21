#include "protocol.h"
#include <string.h>
uint16_t ecg_u16(const uint8_t*p){return (uint16_t)p[0]|(uint16_t)p[1]<<8;}
uint32_t ecg_u32(const uint8_t*p){return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;}
uint64_t ecg_u64(const uint8_t*p){return ecg_u32(p)|((uint64_t)ecg_u32(p+4)<<32);}
void ecg_put32(uint8_t*p,uint32_t v){for(int i=0;i<4;i++)p[i]=(uint8_t)(v>>(i*8));}
uint32_t ecg_crc(uint32_t c,const uint8_t*p,size_t n){while(n--){c^=*p++;for(int i=0;i<8;i++)c=(c>>1)^((c&1)?0xedb88320u:0);}return c;}
void ecg_header(uint8_t*p,uint8_t type,uint16_t length,uint64_t seq,uint32_t id,const uint8_t*payload){
 memcpy(p,"ECG1",4);p[4]=1;p[5]=type;p[6]=(uint8_t)length;p[7]=(uint8_t)(length>>8);
 ecg_put32(p+8,(uint32_t)seq);ecg_put32(p+12,(uint32_t)(seq>>32));ecg_put32(p+16,id);
 ecg_put32(p+20,~ecg_crc(ecg_crc(~0u,p,20),payload,length));
}
int ecg_validate(const uint8_t*p,size_t n){
 if(n<24||memcmp(p,"ECG1",4)||p[4]!=1||ecg_u16(p+6)>ECG_MAX_PAYLOAD||n!=24u+ecg_u16(p+6))return 0;
 return ecg_u32(p+20)==~ecg_crc(ecg_crc(~0u,p,20),p+24,n-24);
}
