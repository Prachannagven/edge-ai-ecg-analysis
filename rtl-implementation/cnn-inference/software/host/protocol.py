"""Byte-identical UART protocol shared with standalone firmware."""
import struct
import zlib
HEADER=struct.Struct('<4sBBHQII')
HELLO,RAW,WINDOW,RESULT,ERROR,STATUS=1,2,3,0x80,0x81,0x82
def encode(kind,payload=b'',sequence=0,packet_id=0):
    if len(payload)>10000:raise ValueError('payload too large')
    h=HEADER.pack(b'ECG1',1,kind,len(payload),sequence,packet_id,0)
    return h[:20]+struct.pack('<I',zlib.crc32(payload,zlib.crc32(h[:20])))+payload
def decode(packet):
    if len(packet)<24:raise ValueError('short header')
    magic,v,kind,n,seq,id,crc=HEADER.unpack_from(packet)
    if magic!=b'ECG1' or v!=1 or n>10000 or len(packet)!=24+n:raise ValueError('bad header')
    if zlib.crc32(packet[24:],zlib.crc32(packet[:20]))!=crc:raise ValueError('CRC mismatch')
    return kind,seq,id,packet[24:]
def receive(port):
    def exact(n):
        b=bytearray()
        while len(b)<n:
            part=port.read(n-len(b))
            if not part:raise TimeoutError('UART receive timed out')
            b.extend(part)
        return bytes(b)
    h=exact(24)
    n=HEADER.unpack(h)[3]
    if n>10000:raise ValueError('invalid UART length')
    return decode(h+exact(n))
