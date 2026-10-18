#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description="Run/resume the lead experiment matrix")
    p.add_argument("--config",default="config/experiments.json"); p.add_argument("--devices",default="cpu"); p.add_argument("--jobs-per-device",type=int,default=1)
    p.add_argument("--variant",choices=("all","waveform_only","waveform_qrs"),default="all"); p.add_argument("--dry-run",action="store_true"); p.add_argument("--rerun",action="store_true")
    a=p.parse_args(); cp=Path(a.config).resolve(); base=cp.parent.parent; cfg=json.loads(cp.read_text()); variants=cfg["variants"] if a.variant=="all" else [a.variant]
    slots=[d.strip() for d in a.devices.split(",") for _ in range(a.jobs_per_device) if d.strip()]; jobs=[]
    for lead in cfg["lead_configs"]:
        for variant in variants:
            for seed in cfg["seeds"]:
                out=base/cfg["output_root"]/f"{lead}__{variant}__seed{seed}"
                if a.rerun or not (out/"COMPLETE").exists(): jobs.append((lead,variant,seed,out))
    print(f"queued={len(jobs)} slots={slots}")
    if a.dry_run:
        for lead,variant,seed,_ in jobs: print(f"{lead:10s} {variant:14s} seed={seed}")
        return
    if not slots: raise SystemExit("At least one device is required")
    def run_slot(slot_index):
        device=slots[slot_index]; results=[]
        for lead,variant,seed,out in jobs[slot_index::len(slots)]:
            out.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,str(base/"train.py"),"--config",str(cp),"--lead-config",lead,"--variant",variant,"--seed",str(seed),"--device",device,"--resume"]
            with (out/"train.log").open("a") as log: rc=subprocess.run(cmd,cwd=base,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy()).returncode
            results.append((lead,variant,seed,rc))
            if rc: break
        return results
    failures=[]
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        for future in as_completed([pool.submit(run_slot,i) for i in range(min(len(slots),len(jobs)))]):
            for result in future.result():
                print(f"finished={result}",flush=True)
                if result[-1]: failures.append(result)
    if failures: raise SystemExit(f"Failed runs: {failures}")
if __name__=="__main__": main()
