#ifndef ECG_PROTOCOL_H
#define ECG_PROTOCOL_H
#include <stddef.h>
#include <stdint.h>
#define ECG_HEADER_BYTES 24
#define ECG_MAX_PAYLOAD 10000
#define ECG_HELLO 1
#define ECG_RAW 2
#define ECG_WINDOW 3
#define ECG_RESULT 0x80
#define ECG_ERROR 0x81
#define ECG_STATUS 0x82
/* Wire header: "ECG1", version:u8, type:u8, length:u16, sequence:u64,
 * packet_id:u32, crc:u32. All little endian. CRC covers first20+payload. */
uint32_t ecg_crc(uint32_t state,const uint8_t *data,size_t length);
uint16_t ecg_u16(const uint8_t *p);
uint32_t ecg_u32(const uint8_t *p);
uint64_t ecg_u64(const uint8_t *p);
void ecg_put32(uint8_t *p,uint32_t v);
void ecg_header(uint8_t *p,uint8_t type,uint16_t length,uint64_t seq,uint32_t id,const uint8_t *payload);
int ecg_validate(const uint8_t *packet,size_t length);
#endif
