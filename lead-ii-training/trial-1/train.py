#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from leadii.data import LeadIIDataset, compute_lead_ii_scale, load_metadata
from leadii.metrics import calculate_metrics
from leadii.model import LeadIIArrhythmiaCNN


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: LeadIIArrhythmiaCNN, loader: DataLoader, device: torch.device):
    model.eval()
    type_targets, type_scores, any_targets, any_scores, identifiers = [], [], [], [], []
    for waveform, target, ecg_id in loader:
        type_logit, any_logit = model(waveform.to(device, non_blocking=True))
        any_target = target.any(dim=1).to(torch.float32)
        type_targets.append(target.numpy())
        type_scores.append(torch.sigmoid(type_logit).cpu().numpy())
        any_targets.append(any_target.numpy())
        any_scores.append(torch.sigmoid(any_logit).cpu().numpy())
        identifiers.append(ecg_id.numpy())
    type_target = np.concatenate(type_targets)
    type_score = np.concatenate(type_scores)
    any_target = np.concatenate(any_targets)
    any_score = np.concatenate(any_scores)
    result = calculate_metrics(type_target, type_score, any_target, any_score)
    return result, type_target, type_score, any_target, any_score, np.concatenate(identifiers)


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, best_score: float, stale: int, run_spec: dict) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "stale": stale,
            "run_spec": run_spec,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Lead-II two-head arrhythmia model")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, help="Override epochs for a smoke test")
    parser.add_argument("--limit", type=int, help="Limit every partition for a smoke test")
    parser.add_argument("--output-dir", help="Override the configured output directory")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    base = config_path.parent
    config = json.loads(config_path.read_text())
    train_config = config["training"].copy()
    if args.epochs is not None:
        train_config["epochs"] = args.epochs
    root = (base / config["dataset_root"]).resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else (base / config["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)

    frame, all_labels = load_metadata(root)
    labels = list(config["labels"])
    missing = sorted(set(labels) - set(all_labels))
    if missing:
        raise ValueError(f"Unknown PTB-XL labels: {missing}")
    scale = compute_lead_ii_scale(root, frame, base / "artifacts" / "lead_ii_scale.json")
    seed = int(config["seed"])
    seed_all(seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    datasets = {}
    for partition in ("train", "validation", "test"):
        part = frame[frame.partition == partition]
        if args.limit:
            part = part.iloc[: args.limit]
        datasets[partition] = LeadIIDataset(root, part, labels, scale)
    loaders = {
        partition: DataLoader(
            dataset,
            batch_size=train_config["batch_size"],
            shuffle=partition == "train",
            num_workers=train_config["workers"],
            pin_memory=device.type == "cuda",
        )
        for partition, dataset in datasets.items()
    }

    train_frame = frame[frame.partition == "train"]
    type_target = np.stack([[label in codes for label in labels] for codes in train_frame.codes]).astype(np.float32)
    positives = type_target.sum(axis=0)
    negatives = len(type_target) - positives
    if np.any(positives == 0) or np.any(negatives == 0):
        unsupported = [label for label, pos, neg in zip(labels, positives, negatives) if pos == 0 or neg == 0]
        raise ValueError(f"Unsupported training labels: {unsupported}")
    type_pos_weight = np.clip(negatives / positives, 1, 20)
    binary_target = type_target.any(axis=1).astype(np.float32)
    binary_positive = float(binary_target.sum())
    binary_negative = float(len(binary_target) - binary_positive)
    if binary_positive == 0 or binary_negative == 0:
        raise ValueError("Binary target must contain positive and negative training examples")
    binary_pos_weight = np.clip(binary_negative / binary_positive, 1, 20)

    model = LeadIIArrhythmiaCNN(len(labels)).to(device)
    decay, no_decay = [], []
    batch_norm_parameters = {id(parameter) for module in model.modules() if isinstance(module, torch.nn.BatchNorm1d) for parameter in module.parameters()}
    for name, parameter in model.named_parameters():
        (no_decay if name.endswith("bias") or id(parameter) in batch_norm_parameters else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": train_config["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=train_config["learning_rate"],
    )

    def lr_lambda(epoch: int) -> float:
        if epoch < 5:
            return 0.1 + 0.9 * (epoch + 1) / 5
        progress = (epoch - 5) / max(train_config["epochs"] - 5, 1)
        return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    type_weight = torch.tensor(type_pos_weight, dtype=torch.float32, device=device)
    binary_weight = torch.tensor(float(binary_pos_weight), dtype=torch.float32, device=device)
    run_spec = {
        "architecture": "LeadIIArrhythmiaCNN",
        "lead": "II",
        "labels": labels,
        "binary_target": "logical OR of labels",
        "seed": seed,
        "sample_rate": 250,
        "samples": 2500,
        "partitions": {"train": "strat_fold 1-8", "validation": "strat_fold 9", "test": "strat_fold 10"},
        "partition_sizes": {name: len(dataset) for name, dataset in datasets.items()},
        "device": str(device),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }
    (output / "run.json").write_text(json.dumps(run_spec, indent=2) + "\n")

    history_path = output / "history.json"
    history = json.loads(history_path.read_text()) if args.resume and history_path.exists() else []
    start_epoch, best_score, stale = 0, -math.inf, 0
    if args.resume and (output / "last.pt").exists():
        checkpoint = torch.load(output / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_score = float(checkpoint["best_score"])
        stale = int(checkpoint.get("stale", 0))
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        print(f"resumed epoch={start_epoch} best_val_type_macro_ap={best_score:.5f}", flush=True)

    for epoch in range(start_epoch, train_config["epochs"]):
        model.train()
        epoch_started = time.monotonic()
        losses = []
        train_type_targets, train_type_scores, train_any_targets, train_any_scores = [], [], [], []
        for batch_index, (waveform, target, _) in enumerate(loaders["train"], start=1):
            waveform = waveform.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            target_any = target.any(dim=1).to(torch.float32)
            optimizer.zero_grad(set_to_none=True)
            type_logit, any_logit = model(waveform)
            type_loss = torch.nn.functional.binary_cross_entropy_with_logits(type_logit, target, pos_weight=type_weight)
            any_loss = torch.nn.functional.binary_cross_entropy_with_logits(any_logit, target_any, pos_weight=binary_weight)
            loss = type_loss + train_config["any_loss_weight"] * any_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
            train_type_targets.append(target.detach().cpu().numpy())
            train_type_scores.append(torch.sigmoid(type_logit.detach()).cpu().numpy())
            train_any_targets.append(target_any.detach().cpu().numpy())
            train_any_scores.append(torch.sigmoid(any_logit.detach()).cpu().numpy())
            if batch_index == 1 or batch_index % 25 == 0:
                print(
                    f"epoch={epoch:03d} batch={batch_index:04d}/{len(loaders['train']):04d} "
                    f"loss={loss.item():.5f} elapsed={time.monotonic() - epoch_started:.1f}s",
                    flush=True,
                )

        train_result = calculate_metrics(
            np.concatenate(train_type_targets), np.concatenate(train_type_scores),
            np.concatenate(train_any_targets), np.concatenate(train_any_scores),
        )
        validation_result, *_ = evaluate(model, loaders["validation"], device)
        scheduler.step()
        score = validation_result["type_macro_ap"]
        improved = score > best_score + 0.0001
        if improved:
            best_score, stale = score, 0
            save_checkpoint(output / "best.pt", model, optimizer, scheduler, epoch, best_score, stale, run_spec)
        else:
            stale += 1
        save_checkpoint(output / "last.pt", model, optimizer, scheduler, epoch, best_score, stale, run_spec)
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "learning_rate": optimizer.param_groups[0]["lr"], "train": train_result, "validation": validation_result}
        history.append(record)
        history_path.write_text(json.dumps(history, indent=2) + "\n")
        print(
            f"epoch={epoch:03d} loss={record['loss']:.5f} "
            f"train_type_label_acc={train_result['type_label_accuracy']:.5f} "
            f"train_type_exact_acc={train_result['type_exact_accuracy']:.5f} "
            f"val_type_label_acc={validation_result['type_label_accuracy']:.5f} "
            f"val_type_exact_acc={validation_result['type_exact_accuracy']:.5f} "
            f"val_type_macro_ap={score:.5f} train_any_acc={train_result['any_accuracy']:.5f} "
            f"val_any_acc={validation_result['any_accuracy']:.5f} "
            f"val_any_sensitivity={validation_result['any_sensitivity']:.5f} "
            f"val_any_specificity={validation_result['any_specificity']:.5f} "
            f"val_any_f1={validation_result['any_f1']:.5f} val_any_auroc={validation_result['any_auroc']:.5f}",
            flush=True,
        )
        if epoch >= 5 and stale >= train_config["patience"]:
            print(f"early_stop epoch={epoch:03d} stale={stale}", flush=True)
            break

    best_checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model"])
    test_result, test_type_target, test_type_score, test_any_target, test_any_score, test_ids = evaluate(model, loaders["test"], device)
    final = {
        "selected_epoch": int(best_checkpoint["epoch"]),
        "selection_metric": "validation type macro average precision",
        "best_validation_type_macro_ap": float(best_checkpoint["best_score"]),
        "test": test_result,
    }
    (output / "final_test_metrics.json").write_text(json.dumps(final, indent=2) + "\n")
    np.savez_compressed(output / "test_predictions.npz", ecg_id=test_ids, type_target=test_type_target, type_score=test_type_score, any_target=test_any_target, any_score=test_any_score, labels=np.asarray(labels))
    torch.save({"model": best_checkpoint["model"], "run_spec": run_spec, "lead_ii_scale": scale, "best_validation_type_macro_ap": best_checkpoint["best_score"]}, output / "weights.pt")
    print("FINAL_TEST " + " ".join(f"{name}={value:.5f}" for name, value in test_result.items()), flush=True)
    (output / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    main()
