import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
P=Path(__file__).resolve().parents[1]
ROOT=P.parents[1]
sys.path[:0]=[str(P),str(ROOT/'training'),str(ROOT),str(P/'software/host')]
from reference.integer_model import round_shift,quantize_input,load_image,run
from protocol import encode,decode,RAW
from fp32_bundle import BUNDLE, preprocess

class NumericTests(unittest.TestCase):
    def test_ties_even(self):
        for s in range(1,64):
            for q in range(-9,10):
                n=q*(1<<s)+(1<<(s-1))
                expected=q if q%2==0 else q+1
                self.assertEqual(round_shift(n,s),expected)
        self.assertEqual(round_shift(-(1<<78),0),-(1<<78))
    def test_input(self):
        x=np.zeros((2,2500),np.float32);x[0,0]=8;x[1,0]=-8
        q=quantize_input(x);self.assertEqual(q[0,0],32767);self.assertEqual(q[1,0],-32767)
        with self.assertRaises(ValueError):quantize_input(np.full((2,2500),np.nan))
    def test_protocol(self):
        p=encode(RAW,b'example',123456789012,17)
        self.assertEqual(decode(p),(RAW,123456789012,17,b'example'))
        with self.assertRaises(ValueError):decode(p[:-1]+bytes([p[-1]^1]))
    def test_image(self):
        image=P/'model/ptq_bringup/model.bin'
        if not image.exists():self.skipTest('run make export')
        obj=load_image(image)
        with np.load(P/'model/ptq_bringup/trace_0.npz') as trace:
            with np.load(BUNDLE/'reference.npz') as ref:
                out=run(obj,quantize_input(ref['preprocessed']))
            np.testing.assert_array_equal(out,trace['logits'])
        with tempfile.TemporaryDirectory() as d:
            bad=Path(d)/'bad.bin';bad.write_bytes(b'bad')
            with self.assertRaises(ValueError):load_image(bad)

class CParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (P/'build/generated/model_data.h').exists():
            subprocess.run([sys.executable,str(P/'model/generate_firmware_data.py')],check=True)
        cls.tmp=tempfile.TemporaryDirectory()
        so=Path(cls.tmp.name)/'ecg.so'
        subprocess.run(['gcc','-std=c11','-O2','-ffp-contract=off','-shared','-fPIC',
            '-I'+str(P/'build/generated'),str(P/'software/common/preprocess.c'),
            str(P/'software/common/protocol.c'),'-lm','-o',str(so)],check=True)
        cls.lib=ctypes.CDLL(str(so))
        cls.lib.ecg_preprocess.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
        cls.lib.ecg_validate.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        cls.meta=json.loads((BUNDLE/'manifest.json').read_text())
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def compare(self,raw):
        raw=np.ascontiguousarray(raw,dtype=np.float64);packed=np.zeros(2500,np.uint32)
        self.assertEqual(self.lib.ecg_preprocess(raw.ctypes.data,packed.ctypes.data),0)
        q=quantize_input(preprocess(raw,self.meta))
        expected=q[0].astype(np.uint16).astype(np.uint32)|(q[1].astype(np.uint16).astype(np.uint32)<<16)
        np.testing.assert_array_equal(packed,expected)
    def test_golden_preprocessing(self):
        with np.load(BUNDLE/'reference.npz') as ref:self.compare(ref['raw_ecg_mv'])
    def test_edges_and_random(self):
        x=np.zeros((5000,2));x[0]=[1,-1];x[-1]=[-2,2];self.compare(x)
        self.compare(np.random.default_rng(42).normal(0,.3,(5000,2)))
    def test_invalid(self):
        raw=np.zeros((5000,2));out=np.zeros(2500,np.uint32)
        self.assertEqual(self.lib.ecg_preprocess(raw.ctypes.data,out.ctypes.data),-1)
        raw[0,0]=np.nan;self.assertEqual(self.lib.ecg_preprocess(raw.ctypes.data,out.ctypes.data),-1)
    def test_c_protocol_crc(self):
        p=encode(RAW,bytes(range(200)),5000,9)
        self.assertEqual(self.lib.ecg_validate(p,len(p)),1)
        p=p[:-1]+bytes([p[-1]^1]);self.assertEqual(self.lib.ecg_validate(p,len(p)),0)

if __name__=='__main__':unittest.main()
