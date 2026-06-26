import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
MOD = REPO / "example" / "vector_retargeting" / "ha4_metrics.py"


def _load():
    spec = importlib.util.spec_from_file_location("ha4_metrics", MOD)
    m = importlib.util.module_from_spec(spec)
    sys.modules["ha4_metrics"] = m
    spec.loader.exec_module(m)
    return m


def test_align_qpos_by_name_reorders():
    m = _load()
    qpos = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = m.align_qpos_by_name(qpos, ["a", "b", "c"], ["c", "a", "b"])
    assert np.allclose(out, np.array([[3.0, 1.0, 2.0], [6.0, 4.0, 5.0]]))


def test_align_identity_when_same_order():
    m = _load()
    qpos = np.arange(6).reshape(2, 3).astype(float)
    out = m.align_qpos_by_name(qpos, ["x", "y", "z"], ["x", "y", "z"])
    assert np.allclose(out, qpos)
