#!/usr/bin/env python3
"""Create firmware constants without changing the frozen golden bundle."""
import json
from pathlib import Path
import sys
P=Path(__file__).resolve().parents[1]
ROOT=P.parents[1]
sys.path.insert(0,str(P))
from reference.integer_model import load_image
def main():
    image=P/'model/ptq_bringup/model.bin'
    info=load_image(image)
    meta=json.loads((ROOT/'golden/manifest.json').read_text())
    out=P/'build/generated';out.mkdir(parents=True,exist_ok=True)
    words=[int.from_bytes(image.read_bytes()[i:i+4],'little') for i in range(0,49152,4)]
    # Constants are generated; normal source edits use apply_patch.
    (out/'model_data.h').write_text('#ifndef ECG_MODEL_DATA_H\n#define ECG_MODEL_DATA_H\n#include <stdint.h>\n'
      +f'#define ECG_MODEL_CRC 0x{info["crc32"]:08x}u\n#define ECG_MODEL_ID 0x{info["model_id"]:08x}u\n'
      +'static const uint32_t ecg_model[12288]={\n'+','.join(f'0x{w:08x}u' for w in words)+'};\n'
      +'static const double ecg_fir[127]={'+','.join(repr(v) for v in meta['preprocessing']['fir_taps'])+'};\n'
      +'static const double ecg_scales[2]={'+','.join(repr(meta['normalization_scales'][s]) for s in ['II','I'])+'};\n#endif\n')
    print(out/'model_data.h')
if __name__=='__main__':main()
