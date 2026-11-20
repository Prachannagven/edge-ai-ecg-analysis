#!/usr/bin/env python3
"""Compare actual XSim output to packed-image Python and trained QAT forward."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

P = Path(__file__).resolve().parents[1]
ROOT = P.parents[1]
sys.path[:0] = [str(P), str(ROOT / 'training')]
from reference.integer_model import load_image, run
from fp32_bundle import load_bundle

def main():
    qat_dir = ROOT / 'training/lead-ii-i-training/qat'
    spec = importlib.util.spec_from_file_location('quant_model', qat_dir / 'quant_model.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    run_dir = qat_dir / 'runs/qat_seed17'
    meta = json.loads((ROOT / 'golden/manifest.json').read_text())
    checkpoint = run_dir / 'checkpoints' / f"epoch_{meta['qat_epoch']:03d}.pt"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == meta['qat_checkpoint_sha256']
    bootstrap = run_dir / 'bootstrap'
    calibration = json.loads((bootstrap / 'manifest.json').read_text())
    fp32, _ = load_bundle()
    model = module.QATModel(fp32, calibration, load_image(bootstrap / 'model.bin')).eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['model'])
    torch.set_num_threads(4)
    actual = list(csv.DictReader((P / 'build/xsim/rtl_logits.csv').open()))
    assert len(actual) == 39
    image = load_image(ROOT / 'golden/model.bin')
    rows = []
    for n in range(3):
        packed = np.loadtxt(ROOT / f'golden/input_{n}.hex', dtype=np.uint32, converters=lambda s:int(s,16))
        samples = np.stack([(packed & 65535).astype(np.uint16).view(np.int16),
                            (packed >> 16).astype(np.uint16).view(np.int16)])
        reference = run(image, samples)
        waveform = torch.from_numpy((samples.astype(np.float64) * calibration['scales'][0]).astype(np.float32)[None])
        with torch.no_grad(): typed, binary = model.forward_codes(waveform)
        qat = np.r_[int(binary[0]), typed[0].numpy().astype(np.int32)]
        for j in range(13):
            entry = actual[n*13+j]
            assert (int(entry['fixture']), int(entry['logit'])) == (n,j)
            rtl = int(entry['rtl_code'])
            assert rtl == int(reference[j]) == int(qat[j]), (n,j,rtl,reference[j],qat[j])
            rows.append([n,j,int(qat[j]),int(reference[j]),rtl,0])
    out = ROOT / 'docs/rtl-model-docs/validation'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'qat-python-vs-xsim.csv').open('w') as f:
        writer = csv.writer(f);writer.writerow(['fixture','logit','qat_python_code','integer_reference_code','rtl_code','difference']);writer.writerows(rows)
    report = dict(status='PASS', model_id=meta['model_id'], image_sha256=meta['image_sha256'],
                  simulator='Vivado XSim 2026.1', fixtures=['reference','zero','impulse'],
                  comparisons=39, maximum_absolute_code_error=0,
                  scope='Identical quantized windows through trained QAT forward, packed Python integer reference, and RTL; not a dataset-wide RTL accuracy evaluation')
    (out / 'qat-python-vs-xsim.json').write_text(json.dumps(report, indent=2)+'\n')
    shutil.copy2(P / 'build/xsim/stage_2.log', out / 'xsim-validation.txt')
    print(json.dumps(report, indent=2))

if __name__ == '__main__': main()
