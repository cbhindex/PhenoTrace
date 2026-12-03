"""Regression tests for the bundled Pheno-MYCN model and the CLAM-SB baseline switch.

The bundled checkpoint is run on seeded synthetic input (no patient data) and
every output is compared with reference values stored in
``tests/data/golden_pheno_mycn_k6_fold9.json``. Any change to the model code,
the loader or the weights that alters a prediction fails the test.
These tests do not need PyTorch Lightning.

License: GPL-3.0 (see LICENSE).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from phenotrace import PhenoTracePredictor  # noqa: E402
from phenotrace.inference import default_checkpoint_path  # noqa: E402
from phenotrace.models.CLAM_SB import CLAM_SB  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).parent / "data" / "golden_pheno_mycn_k6_fold9.json"
CONFIGS = REPO / "phenotrace" / "configs"


def synthetic_features(spec):
    rng = np.random.RandomState(spec["seed"])
    feats = rng.standard_normal((spec["n_tiles"], spec["dim"])).astype(np.float32)
    return feats * np.float32(spec["scale"])


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text())


@pytest.fixture(scope="module")
def outputs(golden):
    if not default_checkpoint_path().exists():
        message = "bundled checkpoint not found (install from a clone with pip install -e .)"
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)
    predictor = PhenoTracePredictor.from_pretrained(device="cpu")
    return predictor.predict(synthetic_features(golden["input"]))


def test_bundled_model_matches_recorded_outputs(outputs, golden):
    np.testing.assert_allclose(outputs["mycn_probability"], golden["mycn_probability"],
                               rtol=1e-4, atol=1e-6)
    assert outputs["predicted_label"] == golden["predicted_label"]
    np.testing.assert_allclose(outputs["responsibilities"], np.asarray(golden["responsibilities"]),
                               rtol=1e-4, atol=1e-6)
    np.testing.assert_array_equal(outputs["hard_components"], np.asarray(golden["hard_components"]))
    np.testing.assert_allclose(outputs["attention"], np.asarray(golden["attention"]),
                               rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(outputs["anomaly_score"], golden["anomaly_score"], rtol=1e-4)


def test_clam_sb_baseline_has_no_gmm_branch():
    model = CLAM_SB(l=6, use_gmm=False).eval()
    assert not hasattr(model, "ad_layer")
    with torch.no_grad():
        out = model(torch.randn(32, 1024))
    assert out["anomaly_loss"] == 0
    assert out["gmm_scores"] is None
    assert out["feats"] is None
    assert out["Y_prob"].shape == (1, 2)


def test_gmm_branch_is_on_by_default():
    model = CLAM_SB(l=6)
    assert model.use_gmm
    assert model.ad_layer.mu.shape == (6, 1024)


def test_clam_sb_baseline_config_differs_only_in_the_gmm_switch():
    pheno = yaml.safe_load((CONFIGS / "pheno_mycn_k6.yaml").read_text())
    clam = yaml.safe_load((CONFIGS / "clam_sb_baseline.yaml").read_text())
    assert pheno["Model"].pop("use_gmm") is True
    assert clam["Model"].pop("use_gmm") is False
    assert pheno == clam


def test_predictor_rejects_a_checkpoint_without_the_gmm_branch(tmp_path):
    state = {"model." + k: v for k, v in CLAM_SB(l=6, use_gmm=False).state_dict().items()}
    ckpt = tmp_path / "baseline.ckpt"
    torch.save({"state_dict": state}, ckpt)
    with pytest.raises(ValueError, match="no GMM phenotype branch"):
        PhenoTracePredictor.from_pretrained(ckpt_path=ckpt, device="cpu")


def test_predictor_reads_k_from_the_checkpoint(tmp_path):
    state = {"model." + k: v for k, v in CLAM_SB(l=3).state_dict().items()}
    ckpt = tmp_path / "k3.ckpt"
    torch.save({"state_dict": state}, ckpt)
    predictor = PhenoTracePredictor.from_pretrained(ckpt_path=ckpt, device="cpu")
    out = predictor.predict(np.random.RandomState(1).standard_normal((20, 1024)).astype(np.float32))
    assert predictor.num_components == 3
    assert out["responsibilities"].shape == (20, 3)
    assert set(out["hard_components"].tolist()) <= {1, 2, 3}


def test_predictor_rejects_features_of_the_wrong_size():
    with pytest.raises(ValueError, match="1024"):
        PhenoTracePredictor._to_bag(np.zeros((5, 512), dtype=np.float32))
