#!/usr/bin/env python3
from __future__ import annotations

import argparse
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

from trial2.metrics import binary_at_threshold, score_metrics
from trial2.model import LeadIILowFPRCNN


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hard_negative_ranking_loss(logit: torch.Tensor, target: torch.Tensor, margin: float) -> torch.Tensor:
    positives = logit[target.bool()]
    negatives = logit[~target.bool()]
    if positives.numel() == 0 or negatives.numel() == 0:
        return logit.sum() * 0
    count = min(32, positives.numel(), negatives.numel())
    hard_positives = torch.topk(positives, count, largest=False).values
    hard_negatives = torch.topk(negatives, count, largest=True).values
    return torch.nn.functional.softplus(hard_negatives[:, None] - hard_positives[None, :] + margin).mean()


@torch.no_grad()
def evaluate(model: LeadIILowFPRCNN, loader: DataLoader, device: torch.device, max_fpr: float):
    model.eval(); type_targets, type_scores, any_targets, any_scores, identifiers = [], [], [], [], []
    for waveform, target, ecg_id in loader:
        type_logit, any_logit = model(waveform.to(device, non_blocking=True))
        any_target = target.any(dim=1).to(torch.float32)
        type_targets.append(target.numpy()); type_scores.append(torch.sigmoid(type_logit).cpu().numpy())
        any_targets.append(any_target.numpy()); any_scores.append(torch.sigmoid(any_logit).cpu().numpy())
        identifiers.append(ecg_id.numpy())
    type_target = np.concatenate(type_targets); type_score = np.concatenate(type_scores)
    any_target = np.concatenate(any_targets); any_score = np.concatenate(any_scores)
    result = score_metrics(type_target, type_score, any_target, any_score, max_fpr)
    return result, type_target, type_score, any_target, any_score, np.concatenate(identifiers)


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, selection: dict, stale: int, run_spec: dict) -> None:
    torch.save(
        {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "selection": selection, "stale": stale, "run_spec": run_spec,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
        }, path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Lead-II trial 2 for TPR at <=5% FPR")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    config_path = Path(args.config).resolve(); base = config_path.parent
    config = json.loads(config_path.read_text()); train_config = config["training"].copy()
    if args.epochs is not None: train_config["epochs"] = args.epochs
    root = (base / config["dataset_root"]).resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else (base / config["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)

    frame, all_labels = load_metadata(root); labels = list(config["labels"])
    missing = sorted(set(labels) - set(all_labels))
    if missing: raise ValueError(f"Unknown PTB-XL labels: {missing}")
    scale_path = (base / config["shared_scale"]).resolve()
    scale = compute_lead_ii_scale(root, frame, scale_path)
    seed = int(config["seed"]); seed_all(seed); device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")

    datasets = {}
    for partition in ("train", "validation", "test"):
        part = frame[frame.partition == partition]
        if args.limit: part = part.iloc[:args.limit]
        datasets[partition] = LeadIIDataset(root, part, labels, scale)
    loaders = {
        name: DataLoader(ds, batch_size=train_config["batch_size"], shuffle=name == "train",
                           num_workers=train_config["workers"], pin_memory=device.type == "cuda")
        for name, ds in datasets.items()
    }

    train_frame = frame[frame.partition == "train"]
    targets = np.stack([[label in codes for label in labels] for codes in train_frame.codes]).astype(np.float32)
    positives = targets.sum(0); negatives = len(targets) - positives
    if np.any(positives == 0) or np.any(negatives == 0): raise ValueError("Every target requires positive and negative training examples")
    type_pos_weight = np.clip(negatives / positives, 1, 20)
    any_target = targets.any(1).astype(np.float32); any_positive = any_target.sum(); any_negative = len(any_target) - any_positive
    any_pos_weight = float(np.clip(any_negative / any_positive, 1, 20))

    model = LeadIILowFPRCNN(len(labels)).to(device)
    bn_parameters = {id(p) for module in model.modules() if isinstance(module, torch.nn.BatchNorm1d) for p in module.parameters()}
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if name.endswith("bias") or id(parameter) in bn_parameters else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": train_config["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        lr=train_config["learning_rate"],
    )

    def lr_lambda(epoch: int) -> float:
        if epoch < 5: return 0.1 + 0.9 * (epoch + 1) / 5
        progress = (epoch - 5) / max(train_config["epochs"] - 5, 1)
        return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    type_weight = torch.tensor(type_pos_weight, dtype=torch.float32, device=device)
    any_weight = torch.tensor(any_pos_weight, dtype=torch.float32, device=device)
    max_fpr = float(train_config["max_validation_fpr"])
    run_spec = {
        "architecture": "LeadIILowFPRCNN", "lead": "II", "labels": labels,
        "binary_target": "logical OR of labels", "seed": seed, "sample_rate": 250, "samples": 2500,
        "partitions": {"train": "strat_fold 1-8", "validation": "strat_fold 9", "test": "strat_fold 10"},
        "partition_sizes": {name: len(ds) for name, ds in datasets.items()}, "device": str(device),
        "parameter_count": sum(p.numel() for p in model.parameters()), "training": train_config,
        "test_status": "post-hoc development evaluation because fold 10 was viewed in trial 1",
    }
    (output / "run.json").write_text(json.dumps(run_spec, indent=2) + "\n")

    history_path = output / "history.json"; history = json.loads(history_path.read_text()) if args.resume and history_path.exists() else []
    start, stale = 0, 0
    best_selection = {"tpr": -1.0, "fpr": max_fpr, "threshold": float("inf"), "partial_auc": -1.0}
    if args.resume and (output / "last.pt").exists():
        checkpoint = torch.load(output / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"]); scheduler.load_state_dict(checkpoint["scheduler"])
        start = checkpoint["epoch"] + 1; best_selection = checkpoint["selection"]; stale = int(checkpoint.get("stale", 0))
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng") is not None: torch.cuda.set_rng_state_all([x.cpu() for x in checkpoint["cuda_rng"]])
        np.random.set_state(checkpoint["numpy_rng"]); random.setstate(checkpoint["python_rng"])
        print(f"resumed epoch={start} best_val_tpr_at_5pct_fpr={best_selection['tpr']:.5f}", flush=True)

    for epoch in range(start, train_config["epochs"]):
        model.train(); epoch_started = time.monotonic(); losses = []
        train_type_targets, train_type_scores, train_any_targets, train_any_scores = [], [], [], []
        for batch_index, (waveform, target, _) in enumerate(loaders["train"], 1):
            waveform = waveform.to(device, non_blocking=True); target = target.to(device, non_blocking=True)
            target_any = target.any(1).to(torch.float32); optimizer.zero_grad(set_to_none=True)
            type_logit, any_logit = model(waveform)
            type_loss = torch.nn.functional.binary_cross_entropy_with_logits(type_logit, target, pos_weight=type_weight)
            binary_loss = torch.nn.functional.binary_cross_entropy_with_logits(any_logit, target_any, pos_weight=any_weight)
            ranking_loss = hard_negative_ranking_loss(any_logit, target_any, float(train_config["ranking_margin"]))
            loss = (train_config["type_loss_weight"] * type_loss + train_config["binary_loss_weight"] * binary_loss + train_config["ranking_loss_weight"] * ranking_loss)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); losses.append(float(loss.item()))
            train_type_targets.append(target.detach().cpu().numpy()); train_type_scores.append(torch.sigmoid(type_logit.detach()).cpu().numpy())
            train_any_targets.append(target_any.detach().cpu().numpy()); train_any_scores.append(torch.sigmoid(any_logit.detach()).cpu().numpy())
            if batch_index == 1 or batch_index % 25 == 0:
                print(f"epoch={epoch:03d} batch={batch_index:04d}/{len(loaders['train']):04d} loss={loss.item():.5f} elapsed={time.monotonic()-epoch_started:.1f}s", flush=True)

        train_result = score_metrics(np.concatenate(train_type_targets), np.concatenate(train_type_scores), np.concatenate(train_any_targets), np.concatenate(train_any_scores), max_fpr)
        validation_result, *_ = evaluate(model, loaders["validation"], device, max_fpr); scheduler.step()
        point = validation_result["operating_point"]; partial_auc = validation_result["binary_partial_auc_0_to_max_fpr"]
        improved = point["tpr"] > best_selection["tpr"] + 1e-12 or (abs(point["tpr"] - best_selection["tpr"]) <= 1e-12 and partial_auc > best_selection["partial_auc"] + 1e-12)
        selection = {**point, "partial_auc": partial_auc}
        if improved:
            best_selection = selection; stale = 0
            save_checkpoint(output / "best.pt", model, optimizer, scheduler, epoch, best_selection, stale, run_spec)
        else: stale += 1
        save_checkpoint(output / "last.pt", model, optimizer, scheduler, epoch, best_selection, stale, run_spec)
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "learning_rate": optimizer.param_groups[0]["lr"], "train": train_result, "validation": validation_result}
        history.append(record); history_path.write_text(json.dumps(history, indent=2) + "\n")
        train_half = train_result["at_0_5"]; val_half = validation_result["at_0_5"]
        print(
            f"epoch={epoch:03d} loss={record['loss']:.5f} train_any_acc={train_half['accuracy']:.5f} "
            f"val_any_acc={val_half['accuracy']:.5f} val_binary_auroc={validation_result['binary_auroc']:.5f} "
            f"val_tpr_at_5pct_fpr={point['tpr']:.5f} val_fpr={point['fpr']:.5f} val_threshold={point['threshold']:.6f} "
            f"val_type_macro_ap={validation_result['type_macro_ap']:.5f}", flush=True,
        )
        if epoch >= 5 and stale >= train_config["patience"]:
            print(f"early_stop epoch={epoch:03d} stale={stale}", flush=True); break

    best = torch.load(output / "best.pt", map_location=device, weights_only=False); model.load_state_dict(best["model"])
    validation_result, val_type_target, val_type_score, val_any_target, val_any_score, val_ids = evaluate(model, loaders["validation"], device, max_fpr)
    frozen_threshold = float(best["selection"]["threshold"])
    test_result, test_type_target, test_type_score, test_any_target, test_any_score, test_ids = evaluate(model, loaders["test"], device, max_fpr)
    test_frozen = binary_at_threshold(test_any_target, test_any_score, frozen_threshold)
    passed_validation = best["selection"]["tpr"] >= train_config["target_validation_tpr"] and best["selection"]["fpr"] <= max_fpr
    final = {
        "selected_epoch": int(best["epoch"]), "selection_metric": "maximum validation TPR at FPR <= configured maximum",
        "validation_operating_point": best["selection"], "validation_acceptance_passed": bool(passed_validation),
        "frozen_threshold": frozen_threshold, "test_at_frozen_validation_threshold": test_frozen,
        "test_score_metrics": test_result, "test_status": run_spec["test_status"],
    }
    (output / "final_metrics.json").write_text(json.dumps(final, indent=2) + "\n")
    np.savez_compressed(output / "validation_predictions.npz", ecg_id=val_ids, type_target=val_type_target, type_score=val_type_score, any_target=val_any_target, any_score=val_any_score, labels=np.asarray(labels))
    np.savez_compressed(output / "test_predictions.npz", ecg_id=test_ids, type_target=test_type_target, type_score=test_type_score, any_target=test_any_target, any_score=test_any_score, labels=np.asarray(labels))
    torch.save({"model": best["model"], "run_spec": run_spec, "lead_ii_scale": scale, "binary_threshold": frozen_threshold, "validation_operating_point": best["selection"]}, output / "weights.pt")
    print("FINAL_TEST_FROZEN_THRESHOLD " + " ".join(f"{k}={v:.5f}" for k, v in test_frozen.items() if isinstance(v, float)), flush=True)
    (output / "COMPLETE").write_text("ok\n")


if __name__ == "__main__": main()
