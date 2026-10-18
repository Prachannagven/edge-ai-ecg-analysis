#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from ecgtrain.data import PTBXLDataset, build_manifest, compute_scales, load_metadata
from ecgtrain.model import ECGLeadCNN


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def macro_ap(targets: np.ndarray, scores: np.ndarray, mask: np.ndarray) -> float:
    values = [average_precision_score(targets[:, i], scores[:, i]) for i in np.flatnonzero(mask) if np.unique(targets[:, i]).size == 2]
    return float(np.mean(values)) if values else float("nan")


def multilabel_accuracies(targets: np.ndarray, scores: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Return label-wise and exact-match accuracy at the research threshold 0.5."""
    selected_targets = targets[:, mask].astype(bool)
    selected_predictions = scores[:, mask] >= 0.5
    if selected_targets.shape[1] == 0:
        return float("nan"), float("nan")
    return float(np.mean(selected_predictions == selected_targets)), float(np.mean(np.all(selected_predictions == selected_targets, axis=1)))


@torch.no_grad()
def evaluate(model, loader, device, mask):
    model.eval(); ys, ps, ids = [], [], []
    for wave, qrs, target, ecg_id in loader:
        logits = model(wave.to(device), qrs.to(device))
        ys.append(target.numpy()); ps.append(torch.sigmoid(logits).cpu().numpy()); ids.append(ecg_id.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    label_accuracy, exact_accuracy = multilabel_accuracies(y, p, mask)
    metrics = {"macro_ap": macro_ap(y, p, mask), "label_accuracy": label_accuracy, "exact_match_accuracy": exact_accuracy}
    return metrics, y, p, np.concatenate(ids)


def save_checkpoint(path, model, optimizer, scheduler, epoch, score, run_spec):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch, "score": score, "run_spec": run_spec, "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}, path)


def main() -> None:
    p = argparse.ArgumentParser(description="Train one PTB-XL lead-ablation run")
    p.add_argument("--config", default="config/experiments.json"); p.add_argument("--lead-config", required=True)
    p.add_argument("--variant", choices=("waveform_only", "waveform_qrs"), required=True); p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int, help="Override for smoke tests"); p.add_argument("--limit", type=int, help="Limit each partition for smoke tests")
    args = p.parse_args(); config_path = Path(args.config).resolve(); base = config_path.parent.parent
    config = json.loads(config_path.read_text()); lead_spec = config["lead_configs"][args.lead_config]; train_cfg = config["training"].copy()
    if args.epochs: train_cfg["epochs"] = args.epochs
    root = (base / config["dataset_root"]).resolve(); artifacts = (base / config["manifest_dir"]).resolve()
    output = (base / config["output_root"] / f"{args.lead_config}__{args.variant}__seed{args.seed}").resolve(); output.mkdir(parents=True, exist_ok=True)
    frame, labels = load_metadata(root)
    if not (artifacts / "manifest.csv").exists(): frame, labels = build_manifest(root, artifacts)
    else:
        manifest = pd.read_csv(artifacts / "manifest.csv", index_col="ecg_id"); frame["partition"] = manifest.partition
    scales = compute_scales(root, frame, artifacts / "scales.json")
    seed_all(args.seed); device = torch.device(args.device)
    partitions = {}
    for name in ("train", "selection"):
        part = frame[frame.partition == name]
        if args.limit: part = part.iloc[:args.limit]
        partitions[name] = PTBXLDataset(root, part, labels, lead_spec["leads"], scales, lead_spec["qrs_lead"], args.variant == "waveform_qrs", train_cfg["qrs_dropout"] if name == "train" else 0)
    loaders = {name: DataLoader(ds, batch_size=train_cfg["batch_size"], shuffle=name == "train", num_workers=train_cfg["workers"], pin_memory=device.type == "cuda") for name, ds in partitions.items()}
    train_targets = np.stack([[label in codes for label in labels] for codes in frame[frame.partition == "train"].codes]).astype(np.float32)
    positives = train_targets.sum(0); negatives = len(train_targets) - positives; supported = (positives > 0) & (negatives > 0)
    pos_weight = np.clip(np.divide(negatives, positives, out=np.ones_like(positives), where=positives > 0), 1, 20)
    model = ECGLeadCNN(len(lead_spec["leads"]), len(labels)).to(device)
    decay, no_decay = [], []
    bn_prefixes = tuple(f"backbone.{index}." for index in (1, 4, 7, 10, 13))
    for name, parameter in model.named_parameters():
        (no_decay if name.endswith("bias") or name.startswith(bn_prefixes) else decay).append(parameter)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": train_cfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0}], lr=train_cfg["learning_rate"])
    def lr_lambda(epoch):
        if epoch < 5: return 0.1 + 0.9 * (epoch + 1) / 5
        progress = (epoch - 5) / max(train_cfg["epochs"] - 5, 1); return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    weight = torch.tensor(pos_weight, device=device); mask = torch.tensor(supported, device=device, dtype=torch.float32)
    supported_index = mask.bool()
    run_spec = {"lead_config": args.lead_config, "leads": lead_spec["leads"], "qrs_lead": lead_spec["qrs_lead"], "variant": args.variant, "seed": args.seed, "labels": labels, "sample_rate": 250, "samples": 2500}
    (output / "run.json").write_text(json.dumps(run_spec, indent=2) + "\n")
    history_path = output / "history.json"
    start, best, stale = 0, -math.inf, 0
    history = json.loads(history_path.read_text()) if args.resume and history_path.exists() else []
    if args.resume and (output / "last.pt").exists():
        ckpt = torch.load(output / "last.pt", map_location=device, weights_only=False); model.load_state_dict(ckpt["model"]); optimizer.load_state_dict(ckpt["optimizer"]); scheduler.load_state_dict(ckpt["scheduler"]); start = ckpt["epoch"] + 1; best = ckpt["score"]
    for epoch in range(start, train_cfg["epochs"]):
        model.train(); losses = []; epoch_started = time.monotonic()
        train_correct = 0; train_decisions = 0; train_exact = 0; train_examples = 0
        for batch_index, (wave, qrs, target, _) in enumerate(loaders["train"], start=1):
            optimizer.zero_grad(set_to_none=True); logits = model(wave.to(device), qrs.to(device)); target = target.to(device)
            raw = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=weight, reduction="none")
            loss = (raw * mask).sum() / (mask.sum() * target.shape[0]); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); losses.append(loss.item())
            with torch.no_grad():
                supported_predictions = logits[:, supported_index] >= 0
                supported_targets = target[:, supported_index].bool()
                train_correct += int((supported_predictions == supported_targets).sum().item())
                train_decisions += supported_targets.numel()
                train_exact += int(torch.all(supported_predictions == supported_targets, dim=1).sum().item())
                train_examples += target.shape[0]
            if batch_index == 1 or batch_index % 25 == 0:
                elapsed = time.monotonic() - epoch_started
                print(f"epoch={epoch:03d} batch={batch_index:04d}/{len(loaders['train']):04d} loss={loss.item():.5f} elapsed={elapsed:.1f}s", flush=True)
        scheduler.step(); selection, y, pred, ids = evaluate(model, loaders["selection"], device, supported)
        score = selection["macro_ap"]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "train_label_accuracy": train_correct / train_decisions, "train_exact_match_accuracy": train_exact / train_examples, "selection_label_accuracy": selection["label_accuracy"], "selection_exact_match_accuracy": selection["exact_match_accuracy"], "selection_macro_ap": score, "lr": optimizer.param_groups[0]["lr"]})
        improved = score > best + 0.0001
        if improved: best, stale = score, 0; save_checkpoint(output / "best.pt", model, optimizer, scheduler, epoch, score, run_spec)
        else: stale += 1
        save_checkpoint(output / "last.pt", model, optimizer, scheduler, epoch, best, run_spec)
        history_path.write_text(json.dumps(history, indent=2) + "\n")
        print(f"epoch={epoch:03d} loss={history[-1]['loss']:.5f} train_label_acc={history[-1]['train_label_accuracy']:.5f} train_exact_acc={history[-1]['train_exact_match_accuracy']:.5f} selection_label_acc={selection['label_accuracy']:.5f} selection_exact_acc={selection['exact_match_accuracy']:.5f} selection_macro_ap={score:.5f}", flush=True)
        if epoch >= 5 and stale >= train_cfg["patience"]: break
    best_ckpt = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    torch.save({"model": best_ckpt["model"], "run_spec": run_spec, "scales": scales, "supported_labels": supported.tolist(), "best_score": best_ckpt["score"]}, output / "weights.pt")
    (output / "COMPLETE").write_text("ok\n")


if __name__ == "__main__": main()
