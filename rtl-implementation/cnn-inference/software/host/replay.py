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
MODEL_MANIFEST = Path(__file__).resolve().parents[4] / 'golden' / 'manifest.json'
try:
    _manifest=json.loads(MODEL_MANIFEST.read_text())
    TYPE_NAMES=_manifest['labels']
    BINARY_THRESHOLD=1/(1+math.exp(-_manifest['binary_threshold_q16']/65536))
except (OSError,KeyError,ValueError):
    TYPE_NAMES=[f'type_{i}' for i in range(12)]
    BINARY_THRESHOLD=None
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
    if kind!=RESULT:print(f'Board packet: kind=0x{kind:02x}, sequence={seq}, id={id}, data={payload.hex()}',flush=True);return
    if len(payload)!=84:raise ValueError('bad result length')
    w=struct.unpack('<21I',payload);logits=struct.unpack('<13i',payload[28:80])
    if w[0]!=0x52474345:raise ValueError('invalid result magic')
    scores=[1/(1+math.exp(-max(-80,min(80,v/65536)))) for v in logits]
    hr_valid=bool(w[20]&(1<<16))
    valid=bool(w[5]&1)
    if not valid:
        print(f'INFERENCE RESULT | window {w[1]} | INVALID (flags=0x{w[5]:08x})',flush=True)
        return
    decision=bool(w[5]&2)
    threshold_text=f'{BINARY_THRESHOLD:.4f}' if BINARY_THRESHOLD is not None else 'manifest unavailable'
    print(f'INFERENCE RESULT | window {w[1]} | model {w[4]:08x}',flush=True)
    print(f'  Arrhythmia screen: {"YES" if decision else "NO"} '
          f'(model score {scores[0]:.4f}; decision threshold {threshold_text})',flush=True)
    if hr_valid:
        print(f'  Heart rate (QRS detector): {w[20]&0xffff} BPM',flush=True)
    else:
        print('  Heart rate (QRS detector): unavailable for this window',flush=True)
    print('  Condition scores (uncalibrated; these are not clinical probabilities):',flush=True)
    print('    '+' | '.join(f'{name} {score:.3f}' for name,score in zip(TYPE_NAMES,scores[1:])),flush=True)
    print(f'  FPGA inference cycles: {w[6]}',flush=True)
if __name__=='__main__':main()
