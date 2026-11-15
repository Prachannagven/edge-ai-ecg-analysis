#!/usr/bin/env python3
"""Fine-tune folded epoch-11 II+I with exact integer forward operators."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
IP = ROOT / "rtl-implementation/cnn-inference"
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "training/lead-ii-training/trial-1"),
                 str(ROOT / "training/lead-ii-training/trial-3"), str(IP)]
from fp32_bundle import BUNDLE, load_bundle, verify
from leadii.data import load_metadata
from trial3.metrics import score_metrics, minimum_fpr_at_tpr
from trial3.multilead_data import MultiLeadDataset
from reference.integer_model import load_image
from quant_model import QATModel


def save_checkpoint(path: Path, model: QATModel, optimizer, scheduler, epoch: int,
                    spec: dict, result: dict) -> None:
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "epoch": epoch, "run_spec": spec,
        "validation": result, "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
    }, path)


def hard_pair_ranking_loss(logit: torch.Tensor, target: torch.Tensor, margin: float) -> torch.Tensor:
    positive, negative = logit[target.bool()], logit[~target.bool()]
    if positive.numel() == 0 or negative.numel() == 0:
        return logit.sum() * 0
    n = min(32, positive.numel(), negative.numel())
    return torch.nn.functional.softplus(
        torch.topk(negative, n).values[:, None] -
        torch.topk(positive, n, largest=False).values[None, :] + margin
    ).mean()


@torch.no_grad()
def validate(model, loader, device, required_tpr: float, frozen_threshold: int):
    model.eval()
    all_type, all_binary, all_target = [], [], []
    for x, target, _ in loader:
        typed, binary = model(x.to(device, non_blocking=True))
        all_type.append(torch.round(typed.cpu() * 65536).numpy().astype(np.int32))
        all_binary.append(torch.round(binary.cpu() * 65536).numpy().astype(np.int32))
        all_target.append(target.numpy())
    types = np.concatenate(all_type)
    binary = np.concatenate(all_binary)
    labels = np.concatenate(all_target)
    positive = labels.any(axis=1)
    if not positive.any() or positive.all():
        raise ValueError("Validation must contain positive and negative records")
    score = score_metrics(labels, 1 / (1 + np.exp(-np.clip(types / 65536, -80, 80))),
                          positive, 1 / (1 + np.exp(-np.clip(binary / 65536, -80, 80))), [required_tpr])
    point = minimum_fpr_at_tpr(positive, binary, required_tpr)
    q_threshold = int(point["threshold"])
    predictions = binary >= frozen_threshold
    frozen = dict(tp=int(np.sum(predictions & positive)), fn=int(np.sum(~predictions & positive)),
                  fp=int(np.sum(predictions & ~positive)), tn=int(np.sum(~predictions & ~positive)))
    frozen["tpr"] = frozen["tp"] / (frozen["tp"] + frozen["fn"])
    frozen["fpr"] = frozen["fp"] / (frozen["fp"] + frozen["tn"])
    frozen["accuracy"] = (frozen["tp"] + frozen["tn"]) / len(binary)
    point["accuracy"] = (point["tp"] + point["tn"]) / len(binary)
    return {"binary_auroc": score["binary_auroc"], "type_macro_ap": score["type_macro_ap"],
            "selected_q16_threshold": q_threshold, "at_required_tpr": point,
            "at_original_threshold": frozen, "records": len(binary)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=HERE / "runs/qat_seed17")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-train", type=int, help="smoke only; cannot be promoted")
    parser.add_argument("--limit-validation", type=int, help="smoke only; cannot be promoted")
    parser.add_argument("--init-image", type=Path, help="compatible PTQ model.bin and sibling manifest")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    epochs = args.epochs or config["epochs"]
    if epochs <= 0 or args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Invalid epochs or requested CUDA is unavailable")
    torch.set_num_threads(4)
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(config["seed"])
    verify()
    fp32, metadata = load_bundle()
    if metadata["leads"] != ["II", "I"] or len(metadata["labels"]) != 12:
        raise ValueError("Expected the frozen II/I, 12-condition baseline")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise SystemExit(f"Run exists: {output}; use --resume or a new --output")
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    if args.init_image:
        source = args.init_image.resolve()
    else:
        source = output / "bootstrap/model.bin"
        if not source.exists():
            script = IP / "model/export_ptq.py"
            subprocess.run([sys.executable, str(script), "--output", str(source.parent),
                            "--calibration-records", str(config["calibration_records"])], check=True)
    cal_manifest = json.loads((source.parent / "manifest.json").read_text())
    image = load_image(source)
    if cal_manifest["image_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError("Calibration image hash mismatch")
    if cal_manifest["golden_sha256"] != metadata["weights_sha256"]:
        raise ValueError("Calibration does not belong to the frozen FP32 source")
    if source.resolve() != (output / "bootstrap/model.bin").resolve():
        (output / "bootstrap").mkdir(exist_ok=True)
        shutil.copy2(source, output / "bootstrap/model.bin")
        shutil.copy2(source.parent / "manifest.json", output / "bootstrap/manifest.json")
    root = ROOT / "datasets/ptb-xl-dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
    frame, _ = load_metadata(root)
    train = frame[frame.partition == "train"]
    validation = frame[frame.partition == "validation"]
    full_data = args.limit_train is None and args.limit_validation is None
    if args.limit_train: train = train.iloc[:args.limit_train]
    if args.limit_validation:
        positive = validation.codes.map(lambda codes: any(label in codes for label in metadata["labels"]))
        # Stratified smoke sample; the complete fold is always used for release.
        n = args.limit_validation
        if n < 4: raise ValueError("Smoke validation requires at least four records")
        rng = np.random.default_rng(config["seed"])
        yes = validation[positive]; no = validation[~positive]
        half = n // 2
        validation = frame.loc[np.sort(np.r_[rng.choice(yes.index, half, replace=False),
                                            rng.choice(no.index, n-half, replace=False)])]
    datasets = {"train": MultiLeadDataset(root, train, metadata["labels"], ["II", "I"],
                                           metadata["normalization_scales"]),
                "validation": MultiLeadDataset(root, validation, metadata["labels"], ["II", "I"],
                                                metadata["normalization_scales"])}
    device = torch.device(args.device)
    loaders = {name: DataLoader(ds, batch_size=config["batch_size"], shuffle=name == "train",
                 num_workers=config["workers"], pin_memory=device.type == "cuda") for name, ds in datasets.items()}
    labels_full = np.stack([[label in codes for label in metadata["labels"]]
                            for codes in frame[frame.partition == "train"].codes]).astype(np.float32)
    positives = labels_full.sum(0)
    weights = np.clip((len(labels_full) - positives) / positives, 1, 20)
    any_positive = labels_full.any(1)
    binary_weight = float(np.clip((len(any_positive) - any_positive.sum()) / any_positive.sum(), 1, 20))
    type_weight = torch.tensor(weights, device=device)
    any_weight = torch.tensor(binary_weight, device=device)
    model = QATModel(fp32, cal_manifest, image).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                   weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=config["learning_rate"] / 5)
    spec = dict(source_fp32=metadata["model_id"], source_weights_sha256=metadata["weights_sha256"],
                calibration_image_sha256=cal_manifest["image_sha256"],
                leads=["II", "I"], labels=metadata["labels"],
                partitions={"train": "folds1-8", "validation": "fold9", "test": "not used"},
                partition_sizes={k: len(v) for k,v in datasets.items()},
                full_data=full_data, device=str(device), config=config, epochs=epochs)
    spec_path = output / "run.json"
    if args.resume and spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError("Resume configuration or calibration changed")
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    history_path = output / "history.json"
    history = json.loads(history_path.read_text()) if args.resume and history_path.exists() else []
    start_epoch = 1
    if args.resume and (output / "last.pt").exists():
        ckpt = torch.load(output / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"]); optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"]); start_epoch = ckpt["epoch"] + 1
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if device.type == "cuda" and ckpt["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in ckpt["cuda_rng"]])
        np.random.set_state(ckpt["numpy_rng"]); random.setstate(ckpt["python_rng"])
    for epoch in range(start_epoch, epochs + 1):
        model.train(); started = time.monotonic(); losses=[]; correct=total=0
        for batch, (x,target,_) in enumerate(loaders["train"], 1):
            x=x.to(device,non_blocking=True); target=target.to(device,non_blocking=True)
            truth=target.any(1).float()
            optimizer.zero_grad(set_to_none=True)
            type_logit, binary_logit = model(x)
            loss = config["type_loss_weight"] * torch.nn.functional.binary_cross_entropy_with_logits(
                type_logit, target, pos_weight=type_weight)
            loss = loss + config["binary_loss_weight"] * torch.nn.functional.binary_cross_entropy_with_logits(
                binary_logit, truth, pos_weight=any_weight)
            loss = loss + config["ranking_loss_weight"] * hard_pair_ranking_loss(
                binary_logit, truth, config["ranking_margin"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step(); losses.append(float(loss.item()))
            correct += int(((binary_logit.detach() >= 0) == truth.bool()).sum())
            total += len(truth)
            if batch == 1 or batch % 25 == 0:
                print(f"epoch={epoch:03d} batch={batch}/{len(loaders['train'])} "
                      f"loss={loss.item():.5f} train_binary_acc={correct/total:.5f} "
                      f"elapsed={time.monotonic()-started:.1f}s", flush=True)
        result = validate(model, loaders["validation"], device, config["required_tpr"],
                          image["threshold"])
        scheduler.step()
        record = dict(epoch=epoch, train_loss=float(np.mean(losses)), train_binary_accuracy=correct/total,
                      validation=result, seconds=time.monotonic()-started)
        history.append(record); history_path.write_text(json.dumps(history, indent=2) + "\n")
        path = output / "checkpoints" / f"epoch_{epoch:03d}.pt"
        save_checkpoint(path, model, optimizer, scheduler, epoch, spec, result)
        save_checkpoint(output / "last.pt", model, optimizer, scheduler, epoch, spec, result)
        best = min(history, key=lambda r: (r["validation"]["at_required_tpr"]["fpr"],
                                           -r["validation"]["binary_auroc"],
                                           -r["validation"]["type_macro_ap"]))
        (output / "selection.json").write_text(json.dumps({"epoch": best["epoch"],
            "q16_threshold": best["validation"]["selected_q16_threshold"],
            "validation": best["validation"]}, indent=2) + "\n")
        print(f"epoch={epoch:03d} train_loss={record['train_loss']:.5f} "
              f"train_acc={correct/total:.5f} val_tpr={result['at_required_tpr']['tpr']:.5f} "
              f"val_fpr={result['at_required_tpr']['fpr']:.5f} "
              f"val_acc={result['at_required_tpr']['accuracy']:.5f} "
              f"val_auroc={result['binary_auroc']:.5f} val_macro_ap={result['type_macro_ap']:.5f} "
              f"selected_epoch={best['epoch']:03d}", flush=True)
    (output / "COMPLETE").write_text("ok\n")
    print(f"QAT run complete: {output}", flush=True)


if __name__ == "__main__":
    main()
