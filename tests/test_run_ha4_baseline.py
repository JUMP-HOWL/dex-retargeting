import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EVDIR = REPO / "example" / "vector_retargeting"
CACHE = Path(
    "/home/sharpa/dextercap/Assets/DexterHandObjects/replay_cache/"
    "d21_quality50_robot_root_palm_up45_v1"
)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EVDIR / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.mark.skipif(not CACHE.exists(), reason="cache dir not present")
def test_run_batch_two_clips(tmp_path):
    sys.path.insert(0, str(EVDIR))
    _load("retarget_from_cache"); _load("ha4_metrics")
    runner = _load("run_ha4_baseline")
    out = runner.run_batch(str(CACHE), str(tmp_path), scalings=(1.25,), limit=2)
    assert out["n_clips"] == 2
    assert (tmp_path / "report.csv").exists()
    assert (tmp_path / "report_rmse.png").exists()
    assert out["summary"][1.25]["n"] == 2
    assert len(list(tmp_path.glob("baseline_*.npz"))) == 2
