"""PTB-XL lead subsets with the same preprocessing as the Lead-II baseline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import wfdb
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from leadii.data import TAPS


def read_waveform(root: Path, row, leads: list[str]) -> np.ndarray:
    signal, fields = wfdb.rdsamp(str(root / row.filename_hr), channel_names=leads)
    if int(fields["fs"]) != 500 or signal.shape != (5000, len(leads)):
        raise ValueError(f"Unexpected waveform shape/rate for ECG {row.ecg_id}")
    if list(fields["sig_name"]) != leads:
        raise ValueError(f"Unexpected channel order for ECG {row.ecg_id}")
    waveform = resample_poly(signal, 1, 2, axis=0, window=TAPS, padtype="constant")
    if not np.isfinite(waveform).all() or np.any(np.ptp(waveform, axis=0) == 0):
        raise ValueError(f"Invalid waveform for ECG {row.ecg_id}")
    return waveform - waveform.mean(axis=0, keepdims=True)


def compute_scales(root: Path, frame, leads: list[str], output: Path) -> dict[str, float]:
    if not leads or len(set(leads)) != len(leads):
        raise ValueError("Leads must be a nonempty list of unique channel names")
    if output.exists():
        scales = json.loads(output.read_text())
        if set(scales) != set(leads) or any(not np.isfinite(scales[lead]) or scales[lead] <= 0 for lead in leads):
            raise ValueError("Cached training scales do not match the configured leads")
        return scales
    total_square = np.zeros(len(leads), dtype=np.float64)
    count = 0
    training = frame[frame.partition == "train"]
    for index, row in enumerate(training.reset_index().itertuples(), 1):
        waveform = read_waveform(root, row, leads)
        total_square += np.square(waveform).sum(axis=0)
        count += waveform.shape[0]
        if index % 2000 == 0:
            print(f"normalization leads={leads} records={index}/{len(training)}", flush=True)
    if count == 0:
        raise ValueError("Empty training partition")
    values = np.sqrt(total_square / count)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Invalid training scales")
    scales = dict(zip(leads, map(float, values)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scales, indent=2) + "\n")
    return scales


class MultiLeadDataset(Dataset):
    def __init__(self, root: Path, frame, labels: list[str], leads: list[str], scales: dict[str, float]):
        self.root = root
        self.frame = frame.reset_index()
        self.labels = labels
        self.leads = leads
        self.scale = np.asarray([scales[lead] for lead in leads], dtype=np.float64)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        waveform = read_waveform(self.root, row, self.leads)
        waveform = np.clip(waveform / self.scale, -8, 8).astype(np.float32).T.copy()
        target = np.asarray([label in row.codes for label in self.labels], dtype=np.float32)
        return torch.from_numpy(waveform), torch.from_numpy(target), int(row.ecg_id)
