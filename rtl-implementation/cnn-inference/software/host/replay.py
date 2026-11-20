#!/usr/bin/env python3
"""Replay .npy [N,2] II,I physical mV; no implicit lead/unit conversion."""
import argparse
import json
import math
from pathlib import Path
import struct
import threading
import time
import numpy as np
from protocol import encode,receive,HELLO,RAW,WINDOW,RESULT
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',required=True);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--quantized',action='store_true',help='send prequantized [2,2500] int16, one window')
    a=p.parse_args()
    import serial
    with serial.Serial(a.port,115200,timeout=15,write_timeout=5) as ser:
        ser.write(encode(HELLO));print('Board:',receive(ser),flush=True)
        if a.quantized:
            x=np.load(a.input)
            if x.shape!=(2,2500) or x.dtype!=np.int16:raise ValueError('expected [2,2500] int16')
            if np.any(x==-32768):raise ValueError('-32768 is outside the symmetric input range')
            ser.write(encode(WINDOW,x.T.astype('<i2').tobytes(),4999,1))
            print_result(receive(ser));return
        x=np.asarray(np.load(a.input),dtype='<f8')
        if x.ndim!=2 or x.shape[1]!=2 or not np.isfinite(x).all():raise ValueError('expected finite [N,2] mV')
        stop=threading.Event();failures=[]
        def reader():
            while not stop.is_set():
                try:print_result(receive(ser))
                except TimeoutError:continue
                except Exception as e:failures.append(e);return
        t=threading.Thread(target=reader,daemon=True);t.start();start=time.monotonic()
        for first in range(0,len(x),25):
            if failures:raise failures[0]
            wait=start+first/500-time.monotonic()
            if wait>0:time.sleep(wait)
            ser.write(encode(RAW,x[first:first+25].tobytes(),first,first//25))
        time.sleep(2);stop.set()
def print_result(result):
    kind,seq,id,payload=result
    if kind!=RESULT:print(json.dumps(dict(kind=kind,sequence=seq,id=id,data=payload.hex())),flush=True);return
    if len(payload)!=84:raise ValueError('bad result length')
    w=struct.unpack('<21I',payload);logits=struct.unpack('<13i',payload[28:80])
    if w[0]!=0x52474345:raise ValueError('invalid result magic')
    scores=[1/(1+math.exp(-max(-80,min(80,v/65536)))) for v in logits]
    hr_valid=bool(w[20]&(1<<16))
    print(json.dumps(dict(sequence=seq,window_id=w[1],model_id=hex(w[4]),valid=bool(w[5]&1),
          positive=bool(w[5]&2),cycles=w[6],flags=w[5],binary_score=scores[0] if w[5]&1 else None,
          condition_scores=scores[1:] if w[5]&1 else None,
          heart_rate_bpm=(w[20]&0xffff) if hr_valid else None,
          heart_rate_valid=hr_valid)),flush=True)
if __name__=='__main__':main()
