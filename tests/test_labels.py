"""Label versions (datasets/main/exported-labels/) and the Model 1 label experiments. Run after `python -m graffiti prepare`."""
import numpy as np
import pytest

from graffiti import data, experiments, paths
from graffiti.analysis import edge_offsets

# val fingerprints the saved runs were scored on; v1 and v2 must never change
VAL_FP = {"v1": "7f691f1f913b", "v2": "2f0f1fc4c86e", "v3": "08a895e0e95c"}
TRAIN_FP = {"v1": "990008e503a4", "v2": "417cc2a1f924", "v3": "a6a6d0842360"}


@pytest.mark.parametrize("v", list(paths.LABEL_VERSIONS))
def test_label_versions(v):
    assert (paths.EXPORTED_LABELS / f"{paths.LABEL_VERSIONS[v]}.json").exists()
    assert data.label_version(v) == paths.LABEL_VERSIONS[v] and data.label_name(paths.LABEL_VERSIONS[v]) == v
    with data.use_labels(v):
        assert data.labels_fingerprint(data.stems("val")) == VAL_FP[v]
        assert data.labels_fingerprint(data.stems("train")) == TRAIN_FP[v]


def test_current_is_v3():
    assert data.label_version("current") is None and data.label_name(None) == "current"
    assert data.labels_fingerprint(data.stems("val")) == VAL_FP["v3"]


def test_car_experiments():
    """car_v1 / car_v2 / car_v3: the same model and settings on each label version."""
    from graffiti.config import CarConfig
    exps = [experiments.load(f"car_v{i}")[0] for i in (1, 2, 3)]
    assert [data.label_name(e.labels) for e in exps] == ["v1", "v2", "v3"]
    assert all(e.model == "car" and e.config == CarConfig() for e in exps)
    for e in exps:
        with data.use_labels(e.labels):
            assert len(data.resolve(e.train)) == 212


def test_edge_offsets():
    gt = np.zeros((300, 400), bool); gt[100:250, 50:350] = True
    pr = np.zeros_like(gt); pr[112:240, 50:350] = True
    assert edge_offsets(pr, gt) == (12.0, -10.0)
    assert all(np.isnan(edge_offsets(pr, np.zeros_like(gt))))
