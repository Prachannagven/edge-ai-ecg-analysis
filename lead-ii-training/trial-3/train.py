#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trial-1"))
from leadii.data import LeadIIDataset, compute_lead_ii_scale, load_metadata  # noqa: E402

from trial3.metrics import score_metrics
from trial3.model import LeadIITradeoffCNN
from trial3.multilead_data import MultiLeadDataset, compute_scales


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment(waveform: torch.Tensor, config: dict) -> torch.Tensor:
    gain = torch.empty((waveform.shape[0], 1, 1), device=waveform.device).uniform_(config["gain_min"], config["gain_max"])
    noise = torch.randn_like(waveform) * float(config["noise_std"])
    return torch.clamp(waveform * gain + noise, -8, 8)


def hard_pair_ranking_loss(logit: torch.Tensor, target: torch.Tensor, margin: float) -> torch.Tensor:
    positives = logit[target.bool()]
    negatives = logit[~target.bool()]
    if positives.numel() == 0 or negatives.numel() == 0:
        return logit.sum() * 0
    count = min(32, positives.numel(), negatives.numel())
    hard_positives = torch.topk(positives, count, largest=False).values
    hard_negatives = torch.topk(negatives, count, largest=True).values
    return torch.nn.functional.softplus(hard_negatives[:, None] - hard_positives[None, :] + margin).mean()


@torch.no_grad()
def evaluate(model: LeadIITradeoffCNN, loader: DataLoader, device: torch.device, required_tprs: list[float]):
    model.eval(); type_targets, type_scores, any_targets, any_scores = [], [], [], []
    for waveform, target, _ in loader:
        type_logit, any_logit = model(waveform.to(device, non_blocking=True))
        any_target = target.any(dim=1).to(torch.float32)
        type_targets.append(target.numpy()); type_scores.append(torch.sigmoid(type_logit).cpu().numpy())
        any_targets.append(any_target.numpy()); any_scores.append(torch.sigmoid(any_logit).cpu().numpy())
    return score_metrics(
        np.concatenate(type_targets), np.concatenate(type_scores),
        np.concatenate(any_targets), np.concatenate(any_scores), required_tprs,
    )


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, run_spec: dict) -> None:
    torch.save(
        {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "run_spec": run_spec, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
        }, path,
    )


def write_summary(history: list[dict], output: Path, required_tprs: list[float]) -> None:
    rows = []
    for record in history:
        row = {
            "epoch": record["epoch"], "loss": record["loss"],
            "validation_accuracy_at_0_5": record["validation"]["at_0_5"]["accuracy"],
            "validation_auroc": record["validation"]["binary_auroc"],
            "validation_ap": record["validation"]["binary_ap"],
        }
        for target in required_tprs:
            point = record["validation"]["required_tpr_points"][f"{target:.2f}"]
            row[f"fpr_at_tpr_{target:.2f}"] = point["fpr"]
            row[f"threshold_at_tpr_{target:.2f}"] = point["threshold"]
            row[f"achieved_tpr_{target:.2f}"] = point["tpr"]
        rows.append(row)
    with (output / "validation_tradeoffs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    best = {}
    for target in required_tprs:
        key = f"{target:.2f}"
        candidates = [(r["validation"]["required_tpr_points"][key]["fpr"], -r["validation"]["binary_auroc"], r) for r in history]
        _, _, record = min(candidates, key=lambda item: (item[0], item[1]))
        best[key] = {"epoch": record["epoch"], **record["validation"]["required_tpr_points"][key]}
    (output / "best_by_tpr.json").write_text(json.dumps(best, indent=2) + "\n")


def main(default_config: Path | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the configured ECG lead subset and retain every epoch")
    parser.add_argument("--config", default=str(default_config or HERE / "config.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    config_path = Path(args.config).resolve(); base = config_path.parent
    config = json.loads(config_path.read_text()); training = config["training"].copy()
    if args.epochs is not None: training["epochs"] = args.epochs
    required_tprs = [float(value) for value in training["required_tprs"]]
    root = (base / config["dataset_root"]).resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else (base / config["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True); checkpoints = output / "checkpoints"; checkpoints.mkdir(exist_ok=True)
    if (output / "history.json").exists() and not args.resume:
        raise SystemExit(f"Refusing to overwrite existing run: {output}; pass --resume")

    frame, all_labels = load_metadata(root); labels = list(config["labels"])
    missing = sorted(set(labels) - set(all_labels))
    if missing: raise ValueError(f"Unknown PTB-XL labels: {missing}")
    leads = list(config.get("leads", ["II"]))
    scale_path = (base / config["shared_scale"]).resolve()
    if leads == ["II"]:
        scale = compute_lead_ii_scale(root, frame, scale_path)
        scales = {"II": scale}
    else:
        scales = compute_scales(root, frame, leads, scale_path)
    seed = int(config["seed"]); seed_all(seed); device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")

    datasets = {}
    for partition in ("train", "validation"):
        part = frame[frame.partition == partition]
        if args.limit: part = part.iloc[:args.limit]
        datasets[partition] = (
            LeadIIDataset(root, part, labels, scale) if leads == ["II"]
            else MultiLeadDataset(root, part, labels, leads, scales)
        )
    loaders = {
        name: DataLoader(ds, batch_size=training["batch_size"], shuffle=name == "train",
                         num_workers=training["workers"], pin_memory=device.type == "cuda")
        for name, ds in datasets.items()
    }

    # Class weights always come from the complete training partition.  This also
    # keeps --limit useful for smoke tests where rare labels may be absent.
    train_frame = frame[frame.partition == "train"]
    targets = np.stack([[label in codes for label in labels] for codes in train_frame.codes]).astype(np.float32)
    positives = targets.sum(0); negatives = len(targets) - positives
    if np.any(positives == 0) or np.any(negatives == 0): raise ValueError("Every target requires positive and negative training examples")
    type_pos_weight = np.clip(negatives / positives, 1, 20)
    any_target = targets.any(1).astype(np.float32)
    any_pos_weight = float(np.clip((len(any_target) - any_target.sum()) / any_target.sum(), 1, 20))

    model = LeadIITradeoffCNN(len(labels), in_channels=len(leads)).to(device)
    bn_parameters = {id(p) for module in model.modules() if isinstance(module, torch.nn.BatchNorm1d) for p in module.parameters()}
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if name.endswith("bias") or id(parameter) in bn_parameters else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": training["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        lr=training["learning_rate"],
    )

    def lr_lambda(epoch_index: int) -> float:
        if epoch_index < 5: return 0.1 + 0.9 * (epoch_index + 1) / 5
        progress = (epoch_index - 5) / max(training["epochs"] - 5, 1)
        return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    type_weight = torch.tensor(type_pos_weight, dtype=torch.float32, device=device)
    any_weight = torch.tensor(any_pos_weight, dtype=torch.float32, device=device)
    run_spec = {
        "architecture": "LeadIITradeoffCNN", "lead": "+".join(leads), "leads": leads, "normalization_scales": scales, "labels": labels,
        "binary_target": "logical OR of labels", "seed": seed, "sample_rate": 250, "samples": 2500,
        "partitions": {"train": "strat_fold 1-8", "validation": "strat_fold 9", "test": "unused until epoch selection"},
        "partition_sizes": {name: len(ds) for name, ds in datasets.items()}, "device": str(device),
        "parameter_count": sum(p.numel() for p in model.parameters()), "training": training,
    }
    (output / "run.json").write_text(json.dumps(run_spec, indent=2) + "\n")
    print(f"training leads={leads} device={device} epochs={training['epochs']} output={output}", flush=True)

    history_path = output / "history.json"
    history = json.loads(history_path.read_text()) if args.resume and history_path.exists() else []
    start_epoch = 1
    if args.resume and (output / "last.pt").exists():
        checkpoint = torch.load(output / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"]); scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([value.cpu() for value in checkpoint["cuda_rng"]])
        np.random.set_state(checkpoint["numpy_rng"]); random.setstate(checkpoint["python_rng"])
        print(f"resumed epoch={start_epoch:03d}", flush=True)

    for epoch in range(start_epoch, int(training["epochs"]) + 1):
        model.train(); started = time.monotonic(); losses = []
        for batch_index, (waveform, target, _) in enumerate(loaders["train"], 1):
            waveform = augment(waveform.to(device, non_blocking=True), training["augmentation"])
            target = target.to(device, non_blocking=True); target_any = target.any(1).to(torch.float32)
            optimizer.zero_grad(set_to_none=True); type_logit, any_logit = model(waveform)
            type_loss = torch.nn.functional.binary_cross_entropy_with_logits(type_logit, target, pos_weight=type_weight)
            binary_loss = torch.nn.functional.binary_cross_entropy_with_logits(any_logit, target_any, pos_weight=any_weight)
            ranking_loss = hard_pair_ranking_loss(any_logit, target_any, float(training["ranking_margin"]))
            loss = training["type_loss_weight"] * type_loss + training["binary_loss_weight"] * binary_loss + training["ranking_loss_weight"] * ranking_loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); losses.append(float(loss.item()))
            if batch_index == 1 or batch_index % 25 == 0:
                print(f"epoch={epoch:03d} batch={batch_index:04d}/{len(loaders['train']):04d} loss={loss.item():.5f} elapsed={time.monotonic()-started:.1f}s", flush=True)

        validation = evaluate(model, loaders["validation"], device, required_tprs); scheduler.step()
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "learning_rate": optimizer.param_groups[0]["lr"], "validation": validation}
        history.append(record); history_path.write_text(json.dumps(history, indent=2) + "\n")
        epoch_path = checkpoints / f"epoch_{epoch:03d}.pt"
        save_checkpoint(epoch_path, model, optimizer, scheduler, epoch, run_spec)
        save_checkpoint(output / "last.pt", model, optimizer, scheduler, epoch, run_spec)
        write_summary(history, output, required_tprs)
        point_text = " ".join(f"fpr_at_tpr_{target:.2f}={validation['required_tpr_points'][f'{target:.2f}']['fpr']:.5f}" for target in required_tprs)
        print(
            f"epoch={epoch:03d} loss={record['loss']:.5f} val_acc={validation['at_0_5']['accuracy']:.5f} "
            f"val_auroc={validation['binary_auroc']:.5f} val_ap={validation['binary_ap']:.5f} {point_text}",
            flush=True,
        )

    if len(history) >= int(training["epochs"]):
        (output / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    main()
