"""Smoke test of the training script: train one epoch and evaluate, on synthetic data.

Runs ``scripts/train.py`` for each shipped config (Pheno-MYCN, CLAM-SB baseline,
TransMIL) on a tiny random dataset, on the CPU. Needs the ``train`` extra
(PyTorch Lightning); skipped otherwise.

License: GPL-3.0 (see LICENSE).
"""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("pytorch_lightning")
torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "phenotrace" / "configs"


def make_dataset(root):
    """Ten synthetic slides (64 random tiles each) and one split file."""
    feats = root / "feats"
    splits = root / "splits"
    feats.mkdir()
    splits.mkdir()
    gen = torch.Generator().manual_seed(0)
    labels = {f"SLIDE{i:02d}": i % 2 for i in range(10)}
    for slide in labels:
        torch.save(torch.randn(64, 1024, generator=gen), feats / f"{slide}.pt")
    slides = list(labels)
    train, val, test = slides[:6], slides[6:8], slides[8:]
    rows = ["," + ",".join(["train", "train_label", "val", "val_label", "test", "test_label"])]
    for i, s in enumerate(train):
        v = (val[i], labels[val[i]]) if i < len(val) else ("", "")
        t = (test[i], labels[test[i]]) if i < len(test) else ("", "")
        rows.append(f"{i},{s},{labels[s]},{v[0]},{v[1]},{t[0]},{t[1]}")
    (splits / "fold0.csv").write_text("\n".join(rows) + "\n")
    return feats, splits


def run(stage, config, workdir):
    cmd = [sys.executable, str(REPO / "scripts" / "train.py"), "--stage", stage,
           "--fold", "0", "--config", str(config), "--path", "smoke"]
    result = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]


@pytest.mark.parametrize("config_name", ["pheno_mycn_k6", "clam_sb_baseline", "TransMIL"])
def test_train_then_test(config_name, tmp_path):
    if config_name == "TransMIL":
        pytest.importorskip("nystrom_attention")
    feats, splits = make_dataset(tmp_path)
    cfg = yaml.safe_load((CONFIGS / f"{config_name}.yaml").read_text())
    cfg["General"]["epochs"] = 1
    cfg["General"]["log_path"] = str(tmp_path / "logs")
    cfg["Data"]["data_dir"] = str(feats)
    cfg["Data"]["label_dir"] = str(splits)
    cfg["Data"]["train_dataloader"]["num_workers"] = 0
    cfg["Data"]["test_dataloader"]["num_workers"] = 0
    config = tmp_path / f"{config_name}.yaml"
    config.write_text(yaml.safe_dump(cfg))

    run("train", config, tmp_path)
    run_dir = tmp_path / "logs" / config_name / "smoke" / "fold0"
    checkpoints = list(run_dir.glob("epoch=*.ckpt"))
    assert len(checkpoints) == 1

    state = torch.load(checkpoints[0], map_location="cpu")["state_dict"]  # torch < 2.1 here
    has_gmm = "model.ad_layer.mu" in state
    assert has_gmm == (config_name == "pheno_mycn_k6")
    if has_gmm:
        assert state["model.ad_layer.mu"].shape == (6, 1024)

    run("test", config, tmp_path)
    assert (run_dir / "result.csv").exists()
