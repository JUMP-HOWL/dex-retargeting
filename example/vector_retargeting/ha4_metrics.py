import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from dex_retargeting.robot_wrapper import RobotWrapper  # noqa: E402
from pytransform3d import rotations as pr  # noqa: E402

TIP_LINKS = [
    "left_thumb_fingertip", "left_index_fingertip", "left_middle_fingertip",
    "left_ring_fingertip", "left_pinky_fingertip",
]
HA4_URDF = str(REPO / "robots" / "sharpa_ha4" / "left_sharpa_wave_with_wrist.urdf")


def align_qpos_by_name(qpos, src_names, dst_names):
    idx = [list(src_names).index(n) for n in dst_names]
    return np.asarray(qpos)[..., idx]


def fingertip_positions(robot, qpos_TxN, dof_names, tip_links=TIP_LINKS):
    # qpos_TxN given in dof_names order; reorder to robot pinocchio order for FK.
    q = align_qpos_by_name(qpos_TxN, dof_names, robot.dof_joint_names)
    tip_ids = [robot.get_link_index(n) for n in tip_links]
    out = np.zeros((q.shape[0], len(tip_ids), 3), dtype=np.float64)
    for t in range(q.shape[0]):
        robot.compute_forward_kinematics(q[t].astype(np.float64))
        for j, lid in enumerate(tip_ids):
            out[t, j] = robot.get_link_pose(lid)[:3, 3]
    return out


def _origin_position(robot, qpos_TxN, dof_names, origin_link="left_hand_C_MC"):
    q = align_qpos_by_name(qpos_TxN, dof_names, robot.dof_joint_names)
    oid = robot.get_link_index(origin_link)
    out = np.zeros((q.shape[0], 3), dtype=np.float64)
    for t in range(q.shape[0]):
        robot.compute_forward_kinematics(q[t].astype(np.float64))
        out[t] = robot.get_link_pose(oid)[:3, 3]
    return out


def clip_metrics(baseline_qpos, baseline_dof_names, cache_npz_path, robot, scaling):
    d = np.load(cache_npz_path, allow_pickle=True)
    cache_names = list(d["robot_hand_joint_names"])
    d20 = d["robot_hand_joint_targets"].astype(np.float64)            # (T,22) cache order

    base_cache_order = align_qpos_by_name(
        baseline_qpos.astype(np.float64), baseline_dof_names, cache_names
    )
    diff = base_cache_order - d20
    joint_rmse_deg = np.rad2deg(np.sqrt((diff ** 2).mean(axis=0)))    # (22,) cache order

    # fingertip 3D error baseline vs d20 (both via FK)
    tip_base = fingertip_positions(robot, baseline_qpos, baseline_dof_names)
    tip_d20 = fingertip_positions(robot, d20, cache_names)
    fingertip_err_mm = np.linalg.norm(tip_base - tip_d20, axis=-1) * 1000.0

    # tracking-angle sanity: robot (tip-origin) vs scaling * frame_t*(kp_tip - kp0)
    kp = d["hand_keypoints"].astype(float)
    Rm = d["robot_hand_mano_to_robot_local_rotation"].astype(float)
    haa = d["hand_orientations_axis_angle"].astype(float)
    fidx = d["robot_hand_human_finger_idxs"]
    # This baseline assumes the cache keypoint convention used by the driver: origin = keypoint 0
    # and the 5 fingertips at robot_hand_human_finger_idxs == [16,17,18,19,20] (thumb..pinky),
    # matching the config's target_link_human_indices. Fail loudly if a future dataset diverges,
    # rather than silently measuring a reference that differs from what the retargeter optimized.
    assert [int(x) for x in np.asarray(fidx).tolist()] == [16, 17, 18, 19, 20], (
        "tracking-angle metric assumes fingertip keypoint idxs [16,17,18,19,20]; "
        "got %s — driver/metric reference would diverge" % [int(x) for x in np.asarray(fidx).tolist()]
    )
    origin_pos = _origin_position(robot, baseline_qpos, baseline_dof_names)
    robot_vec = tip_base - origin_pos[:, None, :]                        # (T,5,3)
    human_vec = np.zeros_like(robot_vec)
    for t in range(kp.shape[0]):
        frame = Rm @ pr.matrix_from_compact_axis_angle(haa[t]).T
        human_vec[t] = scaling * ((frame @ (kp[t, fidx, :] - kp[t, 0:1, :]).T).T)
    cos = (robot_vec * human_vec).sum(-1) / (
        np.linalg.norm(robot_vec, axis=-1) * np.linalg.norm(human_vec, axis=-1) + 1e-9)
    angle_deg = np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0)))

    return {
        "joint_rmse_deg": joint_rmse_deg,
        "mean_joint_rmse_deg": float(joint_rmse_deg.mean()),
        "fingertip_err_mm_mean": float(fingertip_err_mm.mean()),
        "tracking_angle_median_deg": float(np.median(angle_deg)),
    }
