import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "example" / "vector_retargeting" / "retarget_from_cache.py"
CLIP = Path(
    "/home/sharpa/dextercap/Assets/DexterHandObjects/replay_cache/"
    "d21_quality50_robot_root_palm_up45_v1/"
    "segment_01_rank01_Cuboid_02_3100_3799_ha4_contact.npz"
)


def _load_driver():
    spec = importlib.util.spec_from_file_location("retarget_from_cache", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["retarget_from_cache"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not CLIP.exists(), reason="cache clip not present")
def test_retarget_clip_shape_and_validity():
    mod = _load_driver()
    retargeting = mod.build_ha4_retargeting()
    res = mod.retarget_clip(retargeting, str(CLIP))

    T = np.load(CLIP, allow_pickle=True)["hand_keypoints"].shape[0]
    assert res["qpos"].shape == (T, 22)
    assert len(res["dof_joint_names"]) == 22
    assert np.isfinite(res["qpos"]).all(), "qpos contains NaN/inf"

    # qpos within URDF joint limits. NOTE: Optimizer.set_joint_limit relaxes the
    # nlopt box bounds by epsilon=1e-3 by design, so saturated joints can sit up to
    # ~1e-3 rad outside the URDF limits; allow that documented slack + float32 noise.
    limits = retargeting.optimizer.robot.joint_limits  # (22,2)
    lo, hi = limits[:, 0] - 2e-3, limits[:, 1] + 2e-3
    assert (res["qpos"] >= lo).all() and (res["qpos"] <= hi).all()


@pytest.mark.skipif(not CLIP.exists(), reason="cache clip not present")
def test_tracking_angle_validity():
    # Acceptance: native vector baseline must track human directions well (per-frame frame correct).
    import importlib.util
    mod = _load_driver()
    mspec = importlib.util.spec_from_file_location("ha4_metrics", DRIVER.parent / "ha4_metrics.py")
    M = importlib.util.module_from_spec(mspec)
    sys.modules["ha4_metrics"] = M
    mspec.loader.exec_module(M)
    from dex_retargeting.robot_wrapper import RobotWrapper
    rt = mod.build_ha4_retargeting()
    res = mod.retarget_clip(rt, str(CLIP))
    robot = RobotWrapper(M.HA4_URDF)
    metrics = M.clip_metrics(res["qpos"], res["dof_joint_names"], str(CLIP), robot, res["scaling_factor"])
    assert metrics["tracking_angle_median_deg"] < 10.0, metrics["tracking_angle_median_deg"]
