#!/usr/bin/env python3
"""Board-only exact integer regression; never substitutes for routed timing checks."""
import argparse
import json
from pathlib import Path
import struct
import time
import numpy as np
from protocol import encode,receive,HELLO,RAW,WINDOW,RESULT,ERROR,STATUS
P=Path(__file__).resolve().parents[2]
def result(port,expected,model_id,packet_id,sequence):
    while True:
        kind,seq,id,payload=receive(port)
        if kind==STATUS:
            print('status:',payload.hex(),flush=True);continue
        if kind==ERROR:raise AssertionError(f'firmware error {payload.hex()}')
        if kind!=RESULT or len(payload)!=84:raise AssertionError('unexpected board packet')
        words=struct.unpack('<21I',payload)
        actual=np.array(struct.unpack('<13i',payload[28:80]),dtype=np.int32)
        assert words[20] & 0xfffe0000 == 0,'heart-rate reserved bits'
        if words[20] & (1<<16):assert 30 <= (words[20]&0xffff) <= 240,'heart-rate BPM range'
        assert words[0]==0x52474345 and words[4]==model_id,'magic/model ID'
        assert words[5]&1,'invalid board result'
        assert seq==sequence and (words[2]|words[3]<<32)==sequence,'sequence'
        assert words[1]==packet_id,'job identity'
        np.testing.assert_array_equal(actual,expected)
        return words
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--port',required=True)
    a.add_argument('--fixtures',type=Path,default=P.parents[1]/'golden')
    a.add_argument('--raw-golden',action='store_true',help='also stream golden raw physical-mV input for ten seconds')
    args=a.parse_args()
    import serial
    manifest=json.loads((args.fixtures/'manifest.json').read_text())
    with serial.Serial(args.port,115200,timeout=15,write_timeout=5) as port:
        port.write(encode(HELLO));kind,_,_,_=receive(port)
        assert kind==STATUS,'HELLO did not return STATUS'
        # Firmware numbers actual submitted windows from 1 after boot.
        # Reboot/relaunch the ELF before running this complete regression.
        job=0
        for f in sorted(args.fixtures.glob('input_*.hex')):
            index=f.stem.split('_')[-1]
            packed=np.loadtxt(f,dtype='<u4',converters=lambda s:int(s,16))
            expected=np.loadtxt(args.fixtures/f'expected_{index}.hex',dtype='<u4',converters=lambda s:int(s,16)).view(np.int32)
            job+=1;seq=4999+(job-1)*500;start=time.monotonic()
            port.write(encode(WINDOW,packed.tobytes(),seq,job))
            words=result(port,expected,manifest['model_id'],job,seq)
            hr_valid=bool(words[20]&(1<<16));hr_bpm=words[20]&0xffff
            hr_text=f'{hr_bpm} BPM' if hr_valid else 'not available'
            print(f'PASS fixture {index}: exact logits, HR={hr_text}, PL cycles={words[6]}, UART roundtrip={time.monotonic()-start:.3f}s',flush=True)
        if args.raw_golden:
            with np.load(P.parents[1]/'golden/reference.npz') as ref:raw=ref['raw_ecg_mv'].astype('<f8')
            port.write(encode(HELLO));assert receive(port)[0]==STATUS
            start=time.monotonic()
            for first in range(0,5000,25):
                delay=start+first/500-time.monotonic()
                if delay>0:time.sleep(delay)
                port.write(encode(RAW,raw[first:first+25].tobytes(),first,first//25))
            expected=np.loadtxt(args.fixtures/'expected_0.hex',dtype='<u4',converters=lambda s:int(s,16)).view(np.int32)
            words=result(port,expected,manifest['model_id'],job+1,4999)
            hr_valid=bool(words[20]&(1<<16));hr_bpm=words[20]&0xffff
            hr_text=f'{hr_bpm} BPM' if hr_valid else 'not available'
            print(f'PASS raw golden: ARM preprocessing + DMA + CNN exact logits, HR={hr_text}',flush=True)
if __name__=='__main__':main()
