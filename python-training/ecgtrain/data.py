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

CANONICAL_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
WFDB_LEAD_NAMES = {"aVR": "AVR", "aVL": "AVL", "aVF": "AVF"}
TAPS = firwin(127, 112.5, fs=500, window=("kaiser", 8.6)).astype(np.float64)


def to_wfdb_name(lead: str) -> str:
    return WFDB_LEAD_NAMES.get(lead, lead)


def to_canonical_name(lead: str) -> str:
    reverse = {value: key for key, value in WFDB_LEAD_NAMES.items()}
    return reverse.get(lead, lead)


def verify_metadata_checksums(root: Path) -> None:
    expected = {}
    for line in (root / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1); expected[name.lstrip("*")] = digest
    for name in ("ptbxl_database.csv", "scp_statements.csv", "RECORDS"):
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if expected.get(name) != digest:
            raise ValueError(f"PTB-XL checksum mismatch: {name}")


def load_metadata(root: Path) -> tuple[pd.DataFrame, list[str]]:
    verify_metadata_checksums(root)
    frame = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(root / "scp_statements.csv", index_col=0)
    labels = sorted(str(x) for x in statements.index)
    if len(frame) != 21799 or len(labels) != 71:
        raise ValueError(f"Expected the checksummed PTB-XL 1.0.3 release (21799 metadata rows, 71 labels), got {len(frame)}, {len(labels)}")
    frame["codes"] = frame.scp_codes.map(ast.literal_eval)
    return frame, labels


def _fold9_partition(patient_id: object) -> str:
    digest = hashlib.sha256(f"2026:{patient_id}".encode()).digest()
    return "selection" if digest[0] < 128 else "calibration"


def build_manifest(root: Path, output_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    frame, labels = load_metadata(root)
    frame = frame.copy()
    frame["partition"] = np.where(frame.strat_fold <= 8, "train", "test")
    fold9 = frame.strat_fold == 9
    frame.loc[fold9, "partition"] = frame.loc[fold9, "patient_id"].map(_fold9_partition)
    frame.loc[frame.strat_fold == 10, "partition"] = "test"
    # Verify patient grouping even if an upstream release changes its folds.
    overlap = frame.groupby("patient_id").partition.nunique()
    if (overlap > 1).any():
        raise ValueError("Patient leakage detected across partitions")
    manifest = frame[["patient_id", "strat_fold", "partition", "filename_hr", "scp_codes"]].copy()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_dir / "manifest.csv")
    (output_dir / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    summary = {
        p: {"records": int(len(g)), "patients": int(g.patient_id.nunique())}
        for p, g in manifest.groupby("partition")
    }
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    support = {}
    for partition, group in frame.groupby("partition"):
        support[partition] = {label: int(group.codes.map(lambda codes: label in codes).sum()) for label in labels}
    (output_dir / "label_support.json").write_text(json.dumps(support, indent=2) + "\n")
    return frame, labels


def compute_scales(root: Path, frame: pd.DataFrame, output: Path) -> dict[str, float]:
    if output.exists():
        return json.loads(output.read_text())
    sums = {lead: 0.0 for lead in CANONICAL_LEADS}
    sums2 = {lead: 0.0 for lead in CANONICAL_LEADS}
    counts = {lead: 0 for lead in CANONICAL_LEADS}
    for row in frame[frame.partition == "train"].itertuples():
        signal, fields = wfdb.rdsamp(str(root / row.filename_hr), channel_names=[to_wfdb_name(x) for x in CANONICAL_LEADS])
        for i, raw_lead in enumerate(fields["sig_name"]):
            lead = to_canonical_name(raw_lead)
            x = resample_poly(signal[:, i], 1, 2, window=TAPS, padtype="constant")
            x = x - x.mean()
            sums[lead] += float(x.sum())
            sums2[lead] += float(np.square(x).sum())
            counts[lead] += x.size
    scales = {lead: float(np.sqrt(sums2[lead] / counts[lead] - (sums[lead] / counts[lead]) ** 2)) for lead in CANONICAL_LEADS}
    if any(not np.isfinite(v) or v <= 0 for v in scales.values()):
        raise ValueError("Invalid training-derived scale")
    output.write_text(json.dumps(scales, indent=2) + "\n")
    return scales


def qrs_summary(x_mv: np.ndarray, fs: int = 250) -> np.ndarray:
    try:
        detector = wfdb.processing.XQRS(sig=x_mv.astype(np.float64), fs=fs)
        detector.detect(verbose=False)
        peaks = np.unique(detector.qrs_inds)
    except Exception:
        return np.zeros(8, dtype=np.float32)
    result = np.zeros(8, dtype=np.float32)
    result[4] = min(len(peaks) / 50.0, 1.0)
    if len(peaks) < 2:
        return result
    rr = np.diff(peaks) / fs
    keep = (rr >= 0.25) & (rr <= 2.5)
    kept = rr[keep]
    result[5] = keep.mean()
    if kept.size:
        result[0] = np.clip(kept.mean() / 2.5, 0, 1)
        result[1] = np.clip(kept.std(), 0, 1)
        result[6] = 1
    pair = keep[:-1] & keep[1:]
    if pair.any():
        delta = np.diff(rr)[pair]
        result[2] = np.clip(np.sqrt(np.mean(delta**2)), 0, 1)
        result[3] = np.mean(np.abs(delta) > 0.05)
        result[7] = 1
    return result


class PTBXLDataset(Dataset):
    def __init__(self, root: Path, frame: pd.DataFrame, labels: Sequence[str], leads: Sequence[str], scales: dict[str, float], qrs_lead: str, use_qrs: bool, qrs_dropout: float = 0.0) -> None:
        self.root, self.frame, self.labels = root, frame.reset_index(), list(labels)
        self.leads, self.scales = list(leads), scales
        self.qrs_lead, self.use_qrs, self.qrs_dropout = qrs_lead, use_qrs, qrs_dropout

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        read_leads = list(dict.fromkeys(self.leads + ([self.qrs_lead] if self.use_qrs else [])))
        signal, fields = wfdb.rdsamp(str(self.root / row.filename_hr), channel_names=[to_wfdb_name(x) for x in read_leads])
        by_lead: dict[str, np.ndarray] = {}
        for i, raw_lead in enumerate(fields["sig_name"]):
            lead = to_canonical_name(raw_lead)
            x = resample_poly(signal[:, i], 1, 2, window=TAPS, padtype="constant")
            if x.shape != (2500,) or not np.isfinite(x).all():
                raise ValueError(f"Invalid waveform {row.ecg_id}:{lead}")
            by_lead[lead] = x - x.mean()
        waveform = np.stack([np.clip(by_lead[x] / self.scales[x], -8, 8) for x in self.leads]).astype(np.float32)
        qrs = qrs_summary(by_lead[self.qrs_lead]) if self.use_qrs else np.zeros(8, np.float32)
        if self.qrs_dropout and np.random.random() < self.qrs_dropout:
            qrs.fill(0)
        codes = ast.literal_eval(row.scp_codes) if isinstance(row.scp_codes, str) else row.codes
        target = np.asarray([label in codes for label in self.labels], dtype=np.float32)
        return torch.from_numpy(waveform), torch.from_numpy(qrs), torch.from_numpy(target), int(row.ecg_id)
