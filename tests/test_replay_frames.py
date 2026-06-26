import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
MOD = REPO / "example" / "vector_retargeting" / "replay_isaacsim.py"

BASELINE = Path("/home/sharpa/dex-retargeting/example/vector_retargeting/data/ha4_baseline/baseline_segment_01_rank01_Cuboid_02_3100_3799_ha4_contact.npz")
CACHE = Path("/home/sharpa/dextercap/Assets/DexterHandObjects/replay_cache/d21_quality50_robot_root_palm_up45_v1/segment_01_rank01_Cuboid_02_3100_3799_ha4_contact.npz")


def _load():
    spec = importlib.util.spec_from_file_location("replay_isaacsim", MOD)
    m = importlib.util.module_from_spec(spec)
    sys.modules["replay_isaacsim"] = m
    spec.loader.exec_module(m)
    return m


def test_remap_vepfs_path():
    m = _load()
    assert m.remap_vepfs_path("/mnt/netdata/Team/X/a.usda") == "/mnt/Team/X/a.usda"


def test_xyzw_to_wxyz():
    m = _load()
    out = m._xyzw_to_wxyz(np.array([[1.0, 2.0, 3.0, 4.0]]))
    assert np.allclose(out, np.array([[4.0, 1.0, 2.0, 3.0]]))


def test_reorder_by_name():
    m = _load()
    arr = np.array([[10.0, 20.0, 30.0]])
    out = m._reorder_by_name(arr, ["a", "b", "c"], ["b", "c", "a"])
    assert np.allclose(out, np.array([[20.0, 30.0, 10.0]]))


@pytest.mark.skipif(not (BASELINE.exists() and CACHE.exists()), reason="data not present")
def test_assemble_frames_reorders_joints_by_name():
    m = _load()
    b = np.load(BASELINE, allow_pickle=True)
    base_names = [str(x) for x in b["dof_joint_names"]]
    # simulate an articulation whose joint order is REVERSED vs the baseline
    art_names = list(reversed(base_names))
    frames = m.assemble_frames(str(CACHE), str(BASELINE), art_names)
    T = b["qpos"].shape[0]
    assert frames["joint_pos"].shape == (T, len(art_names))
    assert frames["root_pos"].shape == (T, 3)
    assert frames["root_quat_wxyz"].shape == (T, 4)
    assert frames["obj_quat_wxyz"].shape == (T, 4)
    assert "/mnt/netdata/" not in frames["hand_usd"] and "/mnt/netdata/" not in frames["obj_usd"]
    # name-mapping correctness: joint_pos column for art_names[k] must equal baseline qpos col for that name
    qpos = b["qpos"]
    for k, name in enumerate(art_names):
        src_col = base_names.index(name)
        assert np.allclose(frames["joint_pos"][:, k], qpos[:, src_col])
