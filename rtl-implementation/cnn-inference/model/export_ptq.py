#!/usr/bin/env python3
"""Export a provisional hardware image; QAT must use this same image contract."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import math
import zlib
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
sys.path[:0] = [str(ROOT), str(PROJECT), str(ROOT / "training/lead-ii-training/trial-1"), str(ROOT / "training/lead-ii-training/trial-3")]
from golden.infer import load_bundle, preprocess
from golden.verify import verify
from reference.integer_model import ARCH_ID, MAGIC, LAYERS, quantize_input, load_image, run

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=PROJECT / "model/ptq_bringup")
    ap.add_argument("--calibration-records", type=int, default=1024)
    ap.add_argument("--synthetic-only", action="store_true", help="smoke fixture, never an approved/calibrated model")
    args = ap.parse_args()
    if args.calibration_records < 1: raise ValueError("calibration size")
    verify(); torch.set_num_threads(4)
    model, meta = load_bundle()
    peaks = [0.] * 6
    handles = []
    for i, module in enumerate([model.backbone[j] for j in (2,5,8,11,14)] + [model.activation]):
        def hook(_, __, output, i=i): peaks[i] = max(peaks[i], float(output.abs().max()))
        handles.append(module.register_forward_hook(hook))
    ids = []
    examples = []
    if args.synthetic_only:
        with np.load(ROOT / "golden/reference.npz") as ref:
            with torch.no_grad(): model(torch.from_numpy(ref["preprocessed"]))
    else:
        from leadii.data import load_metadata
        from trial3.multilead_data import MultiLeadDataset
        root = ROOT / "datasets/ptb-xl-dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
        frame, _ = load_metadata(root)
        train = frame[frame.partition == "train"]
        if args.calibration_records > len(train): raise ValueError("too many calibration records")
        chosen = np.sort(np.random.default_rng(17).choice(len(train), args.calibration_records, replace=False))
        selected = train.iloc[chosen]
        ids = list(map(int, selected.index))
        ds = MultiLeadDataset(root, selected, meta["labels"], meta["leads"], meta["normalization_scales"])
        with torch.no_grad():
            for n, (x, _, _) in enumerate(DataLoader(ds, batch_size=32, shuffle=False)):
                model(x)
                if n == 0: examples = [v.numpy().copy() for v in x[:2]]
                if n % 8 == 0: print(f"Calibration {min((n+1)*32,len(ds))}/{len(ds)}", flush=True)
    for h in handles: h.remove()
    scales = [8 / 32767] + [max(p, 1e-9) / 32767 for p in peaks]
    folded = []
    with torch.no_grad():
        for j in range(5):
            conv, bn = model.backbone[j*3], model.backbone[j*3+1]
            a = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            folded.append(((conv.weight * a[:,None,None]).double().numpy(), (bn.bias - bn.running_mean*a).double().numpy()))
        for module in (model.hidden, model.type_head, model.any_head):
            folded.append((module.weight.double().numpy(), module.bias.double().numpy()))
    # Verify algebraic BN folding before quantization.
    with np.load(ROOT / "golden/reference.npz") as ref, torch.no_grad():
        x = torch.from_numpy(ref["preprocessed"])
        y = x
        for i, (w,b) in enumerate(folded[:5]):
            y = torch.relu(torch.nn.functional.conv1d(y, torch.tensor(w,dtype=torch.float32), torch.tensor(b,dtype=torch.float32), stride=2, padding=w.shape[-1]//2))
        p = torch.cat((y.mean(-1),y.amax(-1)),1)
        h = torch.relu(torch.nn.functional.linear(p,torch.tensor(folded[5][0],dtype=torch.float32),torch.tensor(folded[5][1],dtype=torch.float32)))
        types = torch.nn.functional.linear(h,torch.tensor(folded[6][0],dtype=torch.float32),torch.tensor(folded[6][1],dtype=torch.float32))
        binary = torch.nn.functional.linear(h,torch.tensor(folded[7][0],dtype=torch.float32),torch.tensor(folded[7][1],dtype=torch.float32)).squeeze(1)
        orig_types, orig_binary = model(x)
        torch.testing.assert_close(types, orig_types, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(binary, orig_binary, rtol=1e-4, atol=1e-5)
    weights = np.zeros((8,4096), dtype=np.int8)
    params = np.zeros(4096, dtype="<u4")
    model_id = int(hashlib.sha256((meta["weights_sha256"]+str(peaks)+str(ids)).encode()).hexdigest()[:8],16)
    params[:13] = [MAGIC,1,ARCH_ID,32768,16384,2500,8 | 16<<8 | 48<<16,16,-54256 & 0xffffffff,model_id,0,8,229]
    descriptions = []
    for i, ((name,ci,co,lin,lout,k,base,pbase),(w,b)) in enumerate(zip(LAYERS,folded)):
        flat = w.reshape(co,-1)
        ws = np.maximum(np.abs(flat).max(1)/127, 1e-15)
        qw = np.clip(np.rint(flat/ws[:,None]),-127,127).astype(np.int8)
        ain = scales[i] if i < 6 else scales[6]
        aout = scales[i+1] if i < 6 else 1/65536
        qb = np.rint(b/(ain*ws)).astype(np.int64)
        multipliers, shifts = [], []
        for c in range(co):
            bound = abs(int(qb[c])) + ci*k*32767*127
            if bound >= (1<<47): raise OverflowError(f"{name} accumulator bound")
            frac, exp = math.frexp(float(ain*ws[c]/aout))
            mult, shift = round(frac*(1<<30)), 30-exp
            if not (0 < mult < 1<<31 and 0 <= shift <= 63): raise OverflowError("requant parameters")
            row = base+(c//8)*ci*k
            weights[c%8,row:row+ci*k] = qw[c]
            bias = int(qb[c]) & ((1<<64)-1)
            params[16+(pbase+c)*4:20+(pbase+c)*4] = [bias&0xffffffff,bias>>32,mult,shift]
            multipliers.append(mult); shifts.append(shift)
        descriptions.append(dict(name=name,input_scale=ain,output_scale=aout,weight_scales=ws.tolist(),weight_base=base,parameter_base=pbase,fan_in=ci*k))
    blob = weights.tobytes()+params.tobytes()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output / "model.bin").write_bytes(blob)
    words = np.frombuffer(blob,dtype="<u4")
    (args.output / "model.hex").write_text("".join(f"{int(v):08x}\n" for v in words))
    manifest = dict(format_version=1, method="PTQ_BRINGUP_ONLY", synthetic_only=args.synthetic_only,
        model_id=model_id, crc32=zlib.crc32(blob), golden_sha256=meta["weights_sha256"],
        image_sha256=hashlib.sha256(blob).hexdigest(), calibration_ids=ids,
        calibration_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        scales=scales,layers=descriptions,binary_threshold=-54256,
        bias_bound_bits=48,weight_bits=8,activation_bits=16,output_fraction_bits=16)
    (args.output / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    # Synthetic vectors are exported using the actual packed image, not an alternate model.
    image = load_image(args.output / "model.bin")
    with np.load(ROOT / "golden/reference.npz") as ref:
        q = quantize_input(ref["preprocessed"])
    inputs = [q, np.zeros((2,2500),dtype=np.int16)]
    impulse = inputs[1].copy(); impulse[0,0]=32767; impulse[1,-1]=-32767; inputs.append(impulse)
    inputs.extend(quantize_input(x) for x in examples)
    for n, x in enumerate(inputs):
        out, trace = run(image,x,trace=True)
        packed = x[0].astype(np.uint16).astype(np.uint32) | (x[1].astype(np.uint16).astype(np.uint32)<<16)
        (args.output / f"input_{n}.hex").write_text("".join(f"{int(v):08x}\n" for v in packed))
        (args.output / f"expected_{n}.hex").write_text("".join(f"{int(v)&0xffffffff:08x}\n" for v in out))
        np.savez_compressed(args.output / f"trace_{n}.npz", **trace, logits=out)
        writes=[]
        for layer in LAYERS[:5]:
            tensor=trace[layer[0]]
            for group in range(0,tensor.shape[0],8):
                for t in range(tensor.shape[1]): writes.extend(tensor[group:group+8,t])
        for c in range(64): writes.extend([trace['pool'][c],trace['pool'][64+c]])
        for name in ('hidden','types','binary'): writes.extend(trace[name].reshape(-1))
        (args.output / f"writes_{n}.hex").write_text(''.join(f'{int(v)&0xffffffff:08x}\n' for v in writes))
    print(f"Exported {len(blob)} bytes, CRC32={manifest['crc32']:08x} model={model_id:08x}",flush=True)

if __name__ == "__main__": main()
