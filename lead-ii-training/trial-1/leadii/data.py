from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import firwin, resample_poly
from torch.utils.data import Dataset


TAPS = firwin(127, 112.5, fs=500, window=("kaiser", 8.6)).astype(np.float64)


def verify_metadata_checksums(root: Path) -> None:
    expected = {}
    for line in (root / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name.lstrip("*")] = digest
    for name in ("ptbxl_database.csv", "scp_statements.csv", "RECORDS"):
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if expected.get(name) != digest:
            raise ValueError(f"PTB-XL checksum mismatch: {name}")


def load_metadata(root: Path) -> tuple[pd.DataFrame, list[str]]:
    verify_metadata_checksums(root)
    frame = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(root / "scp_statements.csv", index_col=0)
    labels = sorted(str(label) for label in statements.index)
    if len(frame) != 21799 or len(labels) != 71:
        raise ValueError(f"Expected PTB-XL 1.0.3 with 21799 rows and 71 labels; got {len(frame)} rows and {len(labels)} labels")
    frame["codes"] = frame.scp_codes.map(ast.literal_eval)
    frame["partition"] = np.select(
        [frame.strat_fold <= 8, frame.strat_fold == 9, frame.strat_fold == 10],
        ["train", "validation", "test"],
        default="invalid",
    )
    overlap = frame.groupby("patient_id").partition.nunique()
    if (overlap > 1).any():
        raise ValueError("Patient leakage detected across train/validation/test partitions")
    return frame, labels


def compute_lead_ii_scale(root: Path, frame: pd.DataFrame, output: Path) -> float:
    if output.exists():
        value = float(json.loads(output.read_text())["II"])
        if np.isfinite(value) and value > 0:
            return value
        raise ValueError("Cached Lead-II training scale is invalid")
    total = total_square = 0.0
    count = 0
    for row in frame[frame.partition == "train"].itertuples():
        signal, _ = wfdb.rdsamp(str(root / row.filename_hr), channel_names=["II"])
        waveform = resample_poly(signal[:, 0], 1, 2, window=TAPS, padtype="constant")
        waveform = waveform - waveform.mean()
        total += float(waveform.sum())
        total_square += float(np.square(waveform).sum())
        count += waveform.size
    value = float(np.sqrt(total_square / count - (total / count) ** 2))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Calculated Lead-II training scale is invalid")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"II": value}, indent=2) + "\n")
    return value


class LeadIIDataset(Dataset):
    def __init__(self, root: Path, frame: pd.DataFrame, labels: Sequence[str], scale: float) -> None:
        self.root = root
        self.frame = frame.reset_index()
        self.labels = list(labels)
        self.scale = scale

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        signal, fields = wfdb.rdsamp(str(self.root / row.filename_hr), channel_names=["II"])
        if int(fields["fs"]) != 500 or signal.shape != (5000, 1):
            raise ValueError(f"Unexpected Lead-II waveform shape/rate for ECG {row.ecg_id}")
        waveform = resample_poly(signal[:, 0], 1, 2, window=TAPS, padtype="constant")
        if waveform.shape != (2500,) or not np.isfinite(waveform).all() or np.ptp(waveform) == 0:
            raise ValueError(f"Invalid Lead-II waveform for ECG {row.ecg_id}")
        waveform = np.clip((waveform - waveform.mean()) / self.scale, -8, 8).astype(np.float32)[None, :]
        target = np.asarray([label in row.codes for label in self.labels], dtype=np.float32)
        return torch.from_numpy(waveform), torch.from_numpy(target), int(row.ecg_id)
