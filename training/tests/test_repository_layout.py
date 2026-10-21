"""Guard the dataset and scheduler paths affected by the repository move."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_relocated_dataset_configs_resolve_to_repository_datasets():
    configs = list((ROOT / "training").glob("lead-*-training/trial-*/config.json"))
    configs.append(ROOT / "training/python-training/config/experiments.json")
    assert len(configs) == 6
    expected = ROOT / "datasets/ptb-xl-dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
    for config_path in configs:
        config = json.loads(config_path.read_text())
        base = config_path.parent.parent if config_path.parent.name == "config" else config_path.parent
        assert (base / config["dataset_root"]).resolve() == expected


def test_paired_wrappers_keep_shared_trainer():
    for folder in ("lead-ii-i-training", "lead-ii-vi-training"):
        trial = ROOT / "training" / folder / "trial-1"
        assert (trial.parents[1] / "lead-ii-training/trial-3/train.py").is_file()
