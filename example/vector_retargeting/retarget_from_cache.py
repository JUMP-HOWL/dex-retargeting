import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from dex_retargeting.constants import (  # noqa: E402
    RobotName, RetargetingType, HandType, get_default_config_path,
)
from dex_retargeting.retargeting_config import RetargetingConfig  # noqa: E402
from dex_retargeting.seq_retarget import SeqRetargeting  # noqa: E402
from pytransform3d import rotations as pr  # noqa: E402


def build_ha4_retargeting(scaling_factor=None) -> SeqRetargeting:
    RetargetingConfig.set_default_urdf_dir(str(REPO / "robots"))
    cfg_path = get_default_config_path(
        RobotName.sharpa_ha4, RetargetingType.vector, HandType.left
    )
    override = None if scaling_factor is None else {"scaling_factor": float(scaling_factor)}
    return RetargetingConfig.load_from_file(cfg_path, override).build()


def retarget_clip(retargeting: SeqRetargeting, npz_path: str) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    kp = d["hand_keypoints"].astype(np.float64)                           # (T,21,3)
    Rm = d["robot_hand_mano_to_robot_local_rotation"].astype(np.float64)  # (3,3) constant
    haa = d["hand_orientations_axis_angle"].astype(np.float64)            # (T,3) per-frame wrist
    indices = retargeting.optimizer.target_link_human_indices            # (2,5)
    origin_idx, task_idx = indices[0, :], indices[1, :]

    retargeting.reset()
    qpos_list = []
    for t in range(kp.shape[0]):
        # mano->robot frame is PER-FRAME: constant Rm composed with the inverse of the
        # per-frame human wrist orientation. Validated to reproduce cache target dirs to 0.0 deg.
        frame = Rm @ pr.matrix_from_compact_axis_angle(haa[t]).T
        v = kp[t, task_idx, :] - kp[t, origin_idx, :]                    # (5,3) raw human vectors
        ref = (frame @ v.T).T                                            # (5,3) robot frame
        qpos_list.append(retargeting.retarget(ref).copy())
    return {
        "qpos": np.stack(qpos_list, axis=0).astype(np.float32),
        "dof_joint_names": list(retargeting.optimizer.robot.dof_joint_names),
        "scaling_factor": float(retargeting.optimizer.scaling),
        "clip": Path(npz_path).stem,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scaling", type=float, default=None)
    args = ap.parse_args()

    retargeting = build_ha4_retargeting(args.scaling)
    result = retarget_clip(retargeting, args.npz)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **result)
    print(f"[ok] {result['clip']}: qpos {result['qpos'].shape} scaling={result['scaling_factor']} -> {out}")


if __name__ == "__main__":
    main()
