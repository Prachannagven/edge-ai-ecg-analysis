#!/usr/bin/env python3
"""Validation-only FP32 vs integer PTQ evaluation. Does not tune on fold10."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
P=Path(__file__).resolve().parents[1];ROOT=P.parents[1]
sys.path[:0]=[str(P),str(ROOT/'training'),str(ROOT),str(ROOT/'training/lead-ii-training/trial-1'),str(ROOT/'training/lead-ii-training/trial-3')]
from fp32_bundle import load_bundle
from leadii.data import load_metadata
from trial3.multilead_data import MultiLeadDataset
from reference.integer_model import load_image,quantize_input,run
def metrics(y,logits,threshold,pred=None):
    if pred is None:pred=logits>=threshold
    positive=y.astype(bool)
    tp=int((pred&positive).sum());fp=int((pred&~positive).sum())
    fn=int((~pred&positive).sum());tn=int((~pred&~positive).sum())
    return dict(accuracy=(tp+tn)/len(y),tpr=tp/max(1,tp+fn),fpr=fp/max(1,fp+tn),tp=tp,fp=fp,fn=fn,tn=tn,
        auroc=float(roc_auc_score(y,logits)) if len(np.unique(y))==2 else None)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--limit',type=int,default=0)
    a.add_argument('--output',type=Path,default=P/'build/ptq_validation.json');args=a.parse_args()
    model,meta=load_bundle();torch.set_num_threads(4)
    image=load_image(P/'model/ptq_bringup/model.bin')
    root=ROOT/'datasets/ptb-xl-dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3'
    frame,_=load_metadata(root);frame=frame[frame.partition=='validation']
    if len(frame)==0:raise ValueError('validation partition empty')
    if args.limit:frame=frame.iloc[:args.limit]
    ds=MultiLeadDataset(root,frame,meta['labels'],meta['leads'],meta['normalization_scales'])
    fp=[];integer=[];ys=[];types=[]
    for j in range(len(ds)):
        x,y,_=ds[j]
        with torch.no_grad():t,bl=model(x[None])
        fp.append(np.r_[float(bl[0]),t[0].numpy()]);integer.append(run(image,quantize_input(x.numpy()))/65536)
        ys.append(float(y.any()));types.append(y.numpy())
        if j%100==0:print(f'Validation {j+1}/{len(ds)}',flush=True)
    fp=np.array(fp);integer=np.array(integer);ys=np.array(ys);types=np.array(types)
    p=meta['binary_threshold'];threshold=np.log(p/(1-p))
    fp_pred=torch.sigmoid(torch.tensor(fp[:,0],dtype=torch.float32)).numpy()>=np.float32(p)
    report=dict(partition='PTB-XL fold9 validation',records=len(ds),full_validation=not bool(args.limit),
        method='PTQ_BRINGUP_ONLY',model_id=image['model_id'],threshold_frozen=True,
        fp32=metrics(ys,fp[:,0],threshold,fp_pred),integer=metrics(ys,integer[:,0],image['threshold']/65536),
        fp32_decision='torch.float32 sigmoid >= frozen probability threshold',
        integer_decision='Q16.16 logit >= ceil(real logit threshold * 65536)',
        max_abs_logit_error=float(np.abs(fp-integer).max()))
    available=np.flatnonzero(types.sum(0)>0)
    for name,values in [('fp32',fp),('integer',integer)]:
        report[name]['macro_ap']=float(np.mean([average_precision_score(types[:,c],values[:,c+1]) for c in available]))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output.with_suffix('.npz'),fp32_logits=fp,integer_logits=integer,
        binary_targets=ys,type_targets=types,record_ids=frame.index.to_numpy())
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
