#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
import numpy as np
import torch, wfdb
from scipy.signal import resample_poly
from ecgtrain.data import TAPS, qrs_summary, to_canonical_name, to_wfdb_name
from ecgtrain.model import ECGLeadCNN

def main():
    p=argparse.ArgumentParser(description="Infer on one 500 Hz ten-second WFDB record"); p.add_argument("weights"); p.add_argument("record"); p.add_argument("--top",type=int,default=10); p.add_argument("--device",default="cpu"); a=p.parse_args()
    bundle=torch.load(a.weights,map_location=a.device,weights_only=False); spec=bundle["run_spec"]; extra=[spec["qrs_lead"]] if spec["variant"]=="waveform_qrs" else []
    requested=list(dict.fromkeys(spec["leads"]+extra)); signal,fields=wfdb.rdsamp(a.record,channel_names=[to_wfdb_name(x) for x in requested]); by_lead={}
    for i,raw_lead in enumerate(fields["sig_name"]):
        lead=to_canonical_name(raw_lead)
        x=resample_poly(signal[:,i],1,2,window=TAPS,padtype="constant"); by_lead[lead]=x-x.mean()
    wave=np.stack([np.clip(by_lead[x]/bundle["scales"][x],-8,8) for x in spec["leads"]]).astype(np.float32)
    qrs=qrs_summary(by_lead[spec["qrs_lead"]]) if extra else np.zeros(8,np.float32); model=ECGLeadCNN(len(spec["leads"]),len(spec["labels"])); model.load_state_dict(bundle["model"]); model.to(a.device).eval()
    with torch.no_grad(): scores=torch.sigmoid(model(torch.from_numpy(wave[None]).to(a.device),torch.from_numpy(qrs[None]).to(a.device)))[0].cpu().numpy()
    order=np.argsort(scores)[::-1][:a.top]; print(json.dumps({"lead_config":spec["lead_config"],"variant":spec["variant"],"scores":[{"label":spec["labels"][i],"score":float(scores[i])} for i in order]},indent=2))
if __name__=="__main__": main()
