# HA4 Native Vector Retargeting Baseline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reproduce `dex-retargeting`'s native `VectorOptimizer` as a clean baseline that retargets DexterHand human keypoints into HA4 (`left_sharpa_wave_with_wrist`, 22-DOF left hand) finger qpos, driven offline from the existing d20 cache, with a quantified baseline-vs-d20 gap report and an Isaac Sim replay.

**Architecture:** Register HA4 as a `vector`-type robot in the library (enum + config + in-repo asset). A local offline driver feeds each cache clip's `hand_keypoints` (rotated into robot frame) through the unmodified `VectorOptimizer` to produce baseline qpos. A metrics module compares baseline vs the cache's d20 `robot_hand_joint_targets` (mapping joints by name). An Isaac Sim script replays HA4 USD + Cuboid USD kinematically.

**Tech Stack:** Python 3.10, `dex_retargeting` (repo source 0.5.0), pinocchio 3.9, nlopt 2.9, numpy, pytest; Isaac Sim / IsaacLab 2.3.2 (replay only, on dev machine).

## Global Constraints

- **Interpreter (retargeting + tests):** `/home/sharpa/miniconda3/envs/sharpa_tac_rl/bin/python` — local env with pytest 9.0.2 + **working FK** stack (pinocchio 2.7, nlopt 2.7, **numpy 1.26**, torch). **never `pip install` into it** (shared with another project). Use repo source via `PYTHONPATH`/`sys.path`, not the env's installed `dex_retargeting`. (Env notes: `dexmachina` vePFS env runs FK but has NO pytest; the `st` env has pytest but its numpy 2.4 + pinocchio 2.7 combo breaks pinocchio's Boost.Python FK bindings. `sharpa_tac_rl` is the one local env with BOTH pytest AND working FK.)
- **Repo root:** `/home/sharpa/dex-retargeting`. Work on branch `ha4-vector-baseline` (already created; `origin` = `git@github.com:JUMP-HOWL/dex-retargeting.git`).
- **Joint ordering:** ALWAYS map joints by name. `retarget()` returns qpos in `robot.dof_joint_names` order = pinocchio **alphabetical** order (index, middle, pinky, ring, thumb). The cache `robot_hand_joint_names` is **anatomical** order (thumb, index, middle, ring, pinky). They differ.
- **HA4 keypoint convention (from cache metadata):** origin = keypoint 0; 5 fingertips = keypoints `[16,17,18,19,20]` → `[thumb,index,middle,ring,pinky]`. Rotate keypoints into robot frame with cache `robot_hand_mano_to_robot_local_rotation` (3×3) before differencing.
- **Scaling:** geometric fixed `1.25` (mean of HA4/human finger-length ratios). Sensitivity also reported at `1.2` and `1.3`. Native `VectorOptimizer` uses ONE global scaling — do NOT add per-finger scaling.
- **`assets/` is a git submodule (dex-urdf)** — never add HA4 files there. HA4 goes in a new top-level `robots/` dir.
- **Cache data (local):** `/home/sharpa/dextercap/Assets/DexterHandObjects/replay_cache/d21_quality50_robot_root_palm_up45_v1/*_ha4_contact.npz` (50 clips, 700 frames @20fps).
- **HA4 source asset:** `/mnt/netdata/Team/Craftnet/RL/Assets/sharpa_ha4/HA4_URDF_XML/src/left_sharpa_wave/`.
- Commit messages: concise, no AI-attribution trailers.

**Convention used in commands below:**
```bash
PY=/home/sharpa/miniconda3/envs/sharpa_tac_rl/bin/python
REPO=/home/sharpa/dex-retargeting
CLIP=/home/sharpa/dextercap/Assets/DexterHandObjects/replay_cache/d21_quality50_robot_root_palm_up45_v1/segment_01_rank01_Cuboid_02_3100_3799_ha4_contact.npz
```

---

## CORRECTION (2026-06-27): per-frame mano→robot frame

The original Task 4/5 used `kp @ Rᵀ` (constant `mano_to_robot_local_rotation`) to put human keypoints in the robot frame. **This is wrong** — it is 81.5° off the cache's own target directions. Evidence: a per-frame rotation maps `hand_keypoints`→`robot_hand_target_vectors_local` to 0.0°, and `Rm @ wrist_orientationₜ⁻¹` reproduces it exactly. The dataset is self-consistent (FK(d20 qpos)↔target_vectors_local = 0.4°); d20 aligns per-frame via the human wrist orientation.

**Corrected transform (driver `retarget_clip` and metric tracking-angle both use it):**
```python
from pytransform3d import rotations as pr
# per frame t:
frame = Rm @ pr.matrix_from_compact_axis_angle(haa[t]).T   # Rm @ Rw_t^{-1}
ref   = (frame @ (kp[t, task_idx] - kp[t, origin_idx]).T).T  # (5,3) robot frame
```
where `Rm = robot_hand_mano_to_robot_local_rotation`, `haa = hand_orientations_axis_angle (T,3)`.
Validated end-to-end: tracking_angle_median 42.0°→**0.3°**; baseline-vs-d20 gap 11.1° / 7.7mm. A `test_tracking_angle_validity` gate (median < 10°) is added.

---

### Task 1: Import HA4 asset into repo + normalize mesh refs + test harness

**Files:**
- Create: `robots/sharpa_ha4/left_sharpa_wave_with_wrist.urdf` (copied + mesh refs rewritten)
- Create: `robots/sharpa_ha4/meshes/*.STL` (copied, 8.6MB)
- Create: `tests/conftest.py` (make pytest use repo `src`)
- Create: `tests/test_sharpa_ha4_asset.py`

**Interfaces:**
- Produces: in-repo URDF at `robots/sharpa_ha4/left_sharpa_wave_with_wrist.urdf` whose mesh `filename=` entries are repo-relative (`meshes/<name>.STL`), loadable by `RobotWrapper` with `nq=nv=22`.

- [ ] **Step 1: Copy the asset and rewrite `package://` mesh refs**

Run:
```bash
SRC=/mnt/netdata/Team/Craftnet/RL/Assets/sharpa_ha4/HA4_URDF_XML/src/left_sharpa_wave
mkdir -p $REPO/robots/sharpa_ha4/meshes
cp $SRC/meshes/*.STL $REPO/robots/sharpa_ha4/meshes/
# rewrite package://left_sharpa_wave/ -> '' so refs become meshes/<name>.STL (relative, like bundled hands)
sed 's#package://left_sharpa_wave/##g' $SRC/left_sharpa_wave_with_wrist.urdf > $REPO/robots/sharpa_ha4/left_sharpa_wave_with_wrist.urdf
```

- [ ] **Step 2: Verify no `package://` remains and refs are relative**

Run:
```bash
grep -c 'package://' $REPO/robots/sharpa_ha4/left_sharpa_wave_with_wrist.urdf   # expect 0
grep -m1 'filename=' $REPO/robots/sharpa_ha4/left_sharpa_wave_with_wrist.urdf    # expect filename="meshes/...STL"
```
Expected: first prints `0`; second shows `meshes/...STL`.

- [ ] **Step 3: Write `tests/conftest.py` so pytest imports repo source (not the env's installed pkg)**

```python
import sys
from pathlib import Path

# Ensure the repo's own src/ shadows any installed dex_retargeting in site-packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
```

- [ ] **Step 4: Write the failing test**

`tests/test_sharpa_ha4_asset.py`:
```python
import re
from pathlib import Path

import pytest

from dex_retargeting.robot_wrapper import RobotWrapper

REPO = Path(__file__).resolve().parents[1]
URDF = REPO / "robots" / "sharpa_ha4" / "left_sharpa_wave_with_wrist.urdf"


def test_ha4_urdf_loads_with_22_dof():
    robot = RobotWrapper(str(URDF))
    assert robot.dof == 22
    assert len(robot.dof_joint_names) == 22


def test_ha4_mesh_refs_are_relative_and_exist():
    text = URDF.read_text()
    assert "package://" not in text
    filenames = re.findall(r'filename="([^"]+)"', text)
    assert filenames, "no mesh filenames found"
    for fn in filenames:
        assert (URDF.parent / fn).exists(), f"missing mesh: {fn}"


def test_ha4_has_five_fingertip_links():
    robot = RobotWrapper(str(URDF))
    for tip in [
        "left_thumb_fingertip", "left_index_fingertip", "left_middle_fingertip",
        "left_ring_fingertip", "left_pinky_fingertip",
    ]:
        assert tip in robot.link_names
```

- [ ] **Step 5: Run the test**

Run: `cd $REPO && $PY -m pytest tests/test_sharpa_ha4_asset.py -v`
Expected: all 3 tests PASS. (If a mesh ref fails to resolve, fix the `sed` rewrite in Step 1.)

- [ ] **Step 6: Commit**

```bash
cd $REPO
git add robots/sharpa_ha4 tests/conftest.py tests/test_sharpa_ha4_asset.py
git commit -m "feat(ha4): import HA4 left-hand URDF+meshes with repo-relative mesh refs"
```

---

### Task 2: Register HA4 in `constants.py`

**Files:**
- Modify: `src/dex_retargeting/constants.py:24-31` (RobotName enum), `:47-55` (ROBOT_NAME_MAP)
- Create: `tests/test_sharpa_ha4_registration.py`

**Interfaces:**
- Produces: `RobotName.sharpa_ha4`; `ROBOT_NAME_MAP[RobotName.sharpa_ha4] == "sharpa_ha4"`; `get_default_config_path(RobotName.sharpa_ha4, RetargetingType.vector, HandType.left)` → `.../configs/teleop/sharpa_ha4_left.yml`.

- [ ] **Step 1: Write the failing test**

`tests/test_sharpa_ha4_registration.py`:
```python
from dex_retargeting.constants import (
    RobotName, RetargetingType, HandType, ROBOT_NAME_MAP, get_default_config_path,
)


def test_sharpa_ha4_enum_and_map():
    assert RobotName.sharpa_ha4 in ROBOT_NAME_MAP
    assert ROBOT_NAME_MAP[RobotName.sharpa_ha4] == "sharpa_ha4"


def test_sharpa_ha4_config_path():
    p = get_default_config_path(
        RobotName.sharpa_ha4, RetargetingType.vector, HandType.left
    )
    assert p.name == "sharpa_ha4_left.yml"
    assert p.parent.name == "teleop"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd $REPO && $PY -m pytest tests/test_sharpa_ha4_registration.py -v`
Expected: FAIL with `AttributeError: sharpa_ha4` (enum member missing).

- [ ] **Step 3: Add the enum member**

In `src/dex_retargeting/constants.py`, edit the `RobotName` enum (after `panda = enum.auto()`):
```python
class RobotName(enum.Enum):
    allegro = enum.auto()
    shadow = enum.auto()
    svh = enum.auto()
    leap = enum.auto()
    ability = enum.auto()
    inspire = enum.auto()
    panda = enum.auto()
    sharpa_ha4 = enum.auto()
```

- [ ] **Step 4: Add the name mapping**

In `src/dex_retargeting/constants.py`, edit `ROBOT_NAME_MAP` (add the last entry):
```python
ROBOT_NAME_MAP = {
    RobotName.allegro: "allegro_hand",
    RobotName.shadow: "shadow_hand",
    RobotName.svh: "schunk_svh_hand",
    RobotName.leap: "leap_hand",
    RobotName.ability: "ability_hand",
    RobotName.inspire: "inspire_hand",
    RobotName.panda: "panda_gripper",
    RobotName.sharpa_ha4: "sharpa_ha4",
}
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cd $REPO && $PY -m pytest tests/test_sharpa_ha4_registration.py -v`
Expected: both tests PASS.

- [ ] **Step 6: Commit**

```bash
cd $REPO
git add src/dex_retargeting/constants.py tests/test_sharpa_ha4_registration.py
git commit -m "feat(ha4): register sharpa_ha4 robot name + config-path mapping"
```

---

### Task 3: HA4 vector config + build test

**Files:**
- Create: `src/dex_retargeting/configs/teleop/sharpa_ha4_left.yml`
- Create: `tests/test_sharpa_ha4_config.py`

**Interfaces:**
- Consumes: `RobotName.sharpa_ha4` (Task 2); in-repo URDF (Task 1).
- Produces: a buildable vector config; `RetargetingConfig.set_default_urdf_dir(<repo>/robots)` + `load_from_file(.../sharpa_ha4_left.yml).build()` → `SeqRetargeting` with `optimizer.robot.dof == 22` and `optimizer.scaling == 1.25`.

- [ ] **Step 1: Write the config file**

`src/dex_retargeting/configs/teleop/sharpa_ha4_left.yml`:
```yaml
retargeting:
  type: vector
  urdf_path: sharpa_ha4/left_sharpa_wave_with_wrist.urdf

  # Robot-side vectors: each fingertip relative to the palm root (left_hand_C_MC).
  target_origin_link_names: [ "left_hand_C_MC", "left_hand_C_MC", "left_hand_C_MC", "left_hand_C_MC", "left_hand_C_MC" ]
  target_task_link_names:   [ "left_thumb_fingertip", "left_index_fingertip", "left_middle_fingertip", "left_ring_fingertip", "left_pinky_fingertip" ]

  scaling_factor: 1.25

  # Human-side keypoints: origin = kp0 (x5); fingertips = kp 16..20 (thumb,index,middle,ring,pinky).
  target_link_human_indices: [ [ 0, 0, 0, 0, 0 ], [ 16, 17, 18, 19, 20 ] ]

  low_pass_alpha: 1.0
```

- [ ] **Step 2: Write the failing test**

`tests/test_sharpa_ha4_config.py`:
```python
from pathlib import Path

from dex_retargeting.constants import (
    RobotName, RetargetingType, HandType, get_default_config_path,
)
from dex_retargeting.retargeting_config import RetargetingConfig
from dex_retargeting.seq_retarget import SeqRetargeting

REPO = Path(__file__).resolve().parents[1]


def test_sharpa_ha4_config_builds():
    RetargetingConfig.set_default_urdf_dir(str(REPO / "robots"))
    cfg_path = get_default_config_path(
        RobotName.sharpa_ha4, RetargetingType.vector, HandType.left
    )
    retargeting = RetargetingConfig.load_from_file(cfg_path).build()
    assert isinstance(retargeting, SeqRetargeting)
    assert retargeting.optimizer.robot.dof == 22
    assert len(retargeting.optimizer.robot.dof_joint_names) == 22
    assert abs(retargeting.optimizer.scaling - 1.25) < 1e-9
```

- [ ] **Step 3: Run test to verify it fails (then passes)**

Run: `cd $REPO && $PY -m pytest tests/test_sharpa_ha4_config.py -v`
Expected: PASS. (If it fails on a missing link name, cross-check `target_*_link_names` against `RobotWrapper(URDF).link_names`. If yourdfpy errors on mesh loading, confirm Task 1 Step 2.)

- [ ] **Step 4: Commit**

```bash
cd $REPO
git add src/dex_retargeting/configs/teleop/sharpa_ha4_left.yml tests/test_sharpa_ha4_config.py
git commit -m "feat(ha4): add native vector retargeting config (scaling=1.25)"
```

---

### Task 4: Offline driver — cache keypoints → baseline qpos

**Files:**
- Create: `example/vector_retargeting/retarget_from_cache.py`
- Create: `tests/test_retarget_from_cache.py`

**Interfaces:**
- Consumes: Task 3 config; cache npz.
- Produces:
  - `build_ha4_retargeting(scaling_factor: float | None = None) -> SeqRetargeting`
  - `retarget_clip(retargeting: SeqRetargeting, npz_path: str) -> dict` with keys: `qpos` (np.float32 `(T,22)`, **dof_joint_names/pinocchio order**), `dof_joint_names` (list[str], len 22), `scaling_factor` (float), `clip` (str).
  - CLI: `python retarget_from_cache.py --npz <path> --out <path.npz> [--scaling 1.25]`

- [ ] **Step 1: Write the driver module**

`example/vector_retargeting/retarget_from_cache.py`:
```python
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


def build_ha4_retargeting(scaling_factor=None) -> SeqRetargeting:
    RetargetingConfig.set_default_urdf_dir(str(REPO / "robots"))
    cfg_path = get_default_config_path(
        RobotName.sharpa_ha4, RetargetingType.vector, HandType.left
    )
    override = None if scaling_factor is None else {"scaling_factor": float(scaling_factor)}
    return RetargetingConfig.load_from_file(cfg_path, override).build()


def retarget_clip(retargeting: SeqRetargeting, npz_path: str) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    kp = d["hand_keypoints"].astype(np.float64)                       # (T,21,3)
    R = d["robot_hand_mano_to_robot_local_rotation"].astype(np.float64)  # (3,3)
    indices = retargeting.optimizer.target_link_human_indices         # (2,5)
    origin_idx, task_idx = indices[0, :], indices[1, :]

    retargeting.reset()
    qpos_list = []
    for t in range(kp.shape[0]):
        kp_robot = kp[t] @ R.T                                        # rotate mano->robot frame
        ref = kp_robot[task_idx, :] - kp_robot[origin_idx, :]         # (5,3)
        qpos_list.append(retargeting.retarget(ref).copy())
    return {
        "qpos": np.stack(qpos_list, axis=0).astype(np.float32),       # (T,22) pinocchio order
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
```

- [ ] **Step 2: Write the failing test**

`tests/test_retarget_from_cache.py`:
```python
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
```

- [ ] **Step 3: Run test**

Run: `cd $REPO && $PY -m pytest tests/test_retarget_from_cache.py -v`
Expected: PASS (takes ~10-30s; runs the optimizer over 700 frames).

- [ ] **Step 4: Smoke-run the CLI on one clip**

Run:
```bash
cd $REPO/example/vector_retargeting
$PY retarget_from_cache.py --npz $CLIP --out /tmp/ha4_baseline_seg01.npz
```
Expected: `[ok] segment_01...: qpos (700, 22) scaling=1.25 -> /tmp/ha4_baseline_seg01.npz`

- [ ] **Step 5: Commit**

```bash
cd $REPO
git add example/vector_retargeting/retarget_from_cache.py tests/test_retarget_from_cache.py
git commit -m "feat(ha4): offline driver retargeting cache keypoints to baseline qpos"
```

---

### Task 5: Metrics module — name-aligned validity + baseline-vs-d20 gap

**Files:**
- Create: `example/vector_retargeting/ha4_metrics.py`
- Create: `tests/test_ha4_metrics.py`

**Interfaces:**
- Consumes: baseline `qpos`+`dof_joint_names` (Task 4); cache `robot_hand_joint_targets`+`robot_hand_joint_names`; in-repo URDF (Task 1).
- Produces:
  - `align_qpos_by_name(qpos, src_names, dst_names) -> np.ndarray` — reorder last axis from `src_names` to `dst_names`.
  - `fingertip_positions(robot, qpos_TxN, dof_names, tip_links) -> np.ndarray` `(T, len(tip_links), 3)` (FK; `qpos_TxN` in `dof_names` order).
  - `clip_metrics(baseline_qpos, baseline_dof_names, cache_npz_path, robot, scaling) -> dict` with: `joint_rmse_deg` (np `(22,)`, cache order), `mean_joint_rmse_deg` (float), `fingertip_err_mm_mean` (float), `tracking_angle_median_deg` (float).

- [ ] **Step 1: Write the metrics module**

`example/vector_retargeting/ha4_metrics.py`:
```python
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from dex_retargeting.robot_wrapper import RobotWrapper  # noqa: E402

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

    # tracking-angle sanity: robot (tip-origin) vs scaling * R*(kp_tip - kp0)
    kp = d["hand_keypoints"].astype(np.float64)
    R = d["robot_hand_mano_to_robot_local_rotation"].astype(np.float64)
    fidx = d["robot_hand_human_finger_idxs"]
    origin_pos = _origin_position(robot, baseline_qpos, baseline_dof_names)
    robot_vec = tip_base - origin_pos[:, None, :]                     # (T,5,3)
    kp_robot = kp @ R.T                                              # (T,21,3)
    human_vec = scaling * (kp_robot[:, fidx, :] - kp_robot[:, 0:1, :])  # (T,5,3)
    cos = (robot_vec * human_vec).sum(-1) / (
        np.linalg.norm(robot_vec, axis=-1) * np.linalg.norm(human_vec, axis=-1) + 1e-9
    )
    angle_deg = np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0)))

    return {
        "joint_rmse_deg": joint_rmse_deg,
        "mean_joint_rmse_deg": float(joint_rmse_deg.mean()),
        "fingertip_err_mm_mean": float(fingertip_err_mm.mean()),
        "tracking_angle_median_deg": float(np.median(angle_deg)),
    }
```

- [ ] **Step 2: Write the failing unit test (reorder correctness — the key risk)**

`tests/test_ha4_metrics.py`:
```python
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
```

- [ ] **Step 3: Run unit test**

Run: `cd $REPO && $PY -m pytest tests/test_ha4_metrics.py -v`
Expected: both PASS.

- [ ] **Step 4: Integration check — metrics on one real clip (manual, prints numbers)**

Run:
```bash
cd $REPO/example/vector_retargeting
$PY -c "
import numpy as np, retarget_from_cache as R, ha4_metrics as M
from dex_retargeting.robot_wrapper import RobotWrapper
clip='$CLIP'
rt=R.build_ha4_retargeting(); res=R.retarget_clip(rt, clip)
robot=RobotWrapper(M.HA4_URDF)
m=M.clip_metrics(res['qpos'], res['dof_joint_names'], clip, robot, res['scaling_factor'])
print({k:(round(v,3) if np.isscalar(v) else None) for k,v in m.items()})
print('per-joint rmse deg (cache order):', np.round(m['joint_rmse_deg'],1))
"
```
Expected: prints finite numbers; `tracking_angle_median_deg` should be roughly < 20° (validity sanity — if it is large, the frame rotation `R` handling is wrong). Record the numbers; they seed Task 6.

- [ ] **Step 5: Commit**

```bash
cd $REPO
git add example/vector_retargeting/ha4_metrics.py tests/test_ha4_metrics.py
git commit -m "feat(ha4): metrics module (name-aligned validity + baseline-vs-d20 gap)"
```

---

### Task 6: Batch runner + report over 50 clips + scaling sweep

**Files:**
- Create: `example/vector_retargeting/run_ha4_baseline.py`
- Create: `tests/test_run_ha4_baseline.py`

**Interfaces:**
- Consumes: Tasks 4 & 5.
- Produces:
  - `run_batch(cache_dir: str, out_dir: str, scalings=(1.2,1.25,1.3)) -> dict` — writes per-clip baseline npz (for scaling 1.25 only), a `report.csv` (one row per clip×scaling), and per-joint RMSE bar `report_rmse.png`; returns a summary dict.
  - CLI: `python run_ha4_baseline.py --cache_dir <dir> --out_dir <dir> [--limit N]`

- [ ] **Step 1: Write the batch runner**

`example/vector_retargeting/run_ha4_baseline.py`:
```python
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import retarget_from_cache as driver  # noqa: E402
import ha4_metrics as M  # noqa: E402
from dex_retargeting.robot_wrapper import RobotWrapper  # noqa: E402

DEFAULT_SCALINGS = (1.2, 1.25, 1.3)


def run_batch(cache_dir, out_dir, scalings=DEFAULT_SCALINGS, limit=None):
    cache_dir, out_dir = Path(cache_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = sorted(cache_dir.glob("*_ha4_contact.npz"))
    if limit:
        clips = clips[:limit]
    robot = RobotWrapper(M.HA4_URDF)

    rows = []
    rmse_accum = {s: [] for s in scalings}
    for s in scalings:
        rt = driver.build_ha4_retargeting(s)
        for clip in clips:
            res = driver.retarget_clip(rt, str(clip))
            if abs(s - 1.25) < 1e-9:
                np.savez(out_dir / f"baseline_{clip.stem}.npz", **res)
            m = M.clip_metrics(res["qpos"], res["dof_joint_names"], str(clip), robot, s)
            rows.append({
                "clip": clip.stem, "scaling": s,
                "mean_joint_rmse_deg": round(m["mean_joint_rmse_deg"], 4),
                "fingertip_err_mm_mean": round(m["fingertip_err_mm_mean"], 4),
                "tracking_angle_median_deg": round(m["tracking_angle_median_deg"], 4),
            })
            rmse_accum[s].append(m["joint_rmse_deg"])

    with (out_dir / "report.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    _plot_rmse(rmse_accum, robot.dof_joint_names, out_dir / "report_rmse.png")

    summary = {}
    for s in scalings:
        sel = [r for r in rows if abs(r["scaling"] - s) < 1e-9]
        summary[s] = {
            "n": len(sel),
            "mean_joint_rmse_deg": float(np.mean([r["mean_joint_rmse_deg"] for r in sel])),
            "fingertip_err_mm_mean": float(np.mean([r["fingertip_err_mm_mean"] for r in sel])),
            "tracking_angle_median_deg": float(np.mean([r["tracking_angle_median_deg"] for r in sel])),
        }
    return {"n_clips": len(clips), "summary": summary, "out_dir": str(out_dir)}


def _plot_rmse(rmse_accum, dof_names, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(dof_names))
    for s, arrs in rmse_accum.items():
        ax.plot(x, np.mean(arrs, axis=0), marker="o", label=f"scaling={s}")
    ax.set_xticks(x); ax.set_xticklabels(dof_names, rotation=90, fontsize=6)
    ax.set_ylabel("per-joint RMSE vs d20 (deg)"); ax.legend(); fig.tight_layout()
    fig.savefig(out_png, dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    s = run_batch(args.cache_dir, args.out_dir, limit=args.limit)
    print(s)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write the smoke test (2 clips)**

`tests/test_run_ha4_baseline.py`:
```python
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
```

- [ ] **Step 3: Run smoke test**

Run: `cd $REPO && $PY -m pytest tests/test_run_ha4_baseline.py -v`
Expected: PASS (runs 2 clips × 1 scaling; ~1 min).

- [ ] **Step 4: Full run over all 50 clips × 3 scalings**

Run:
```bash
cd $REPO/example/vector_retargeting
$PY run_ha4_baseline.py \
  --cache_dir /home/sharpa/dextercap/Assets/DexterHandObjects/replay_cache/d21_quality50_robot_root_palm_up45_v1 \
  --out_dir $REPO/example/vector_retargeting/data/ha4_baseline
```
Expected: prints summary dict; `data/ha4_baseline/` contains 50 `baseline_*.npz`, `report.csv`, `report_rmse.png`. Confirms acceptance §6-A (all clips finite/in-limits — already enforced) and produces §6-B gap report.

- [ ] **Step 5: Commit code (NOT the generated data)**

```bash
cd $REPO
echo "example/vector_retargeting/data/ha4_baseline/" >> .gitignore
git add example/vector_retargeting/run_ha4_baseline.py tests/test_run_ha4_baseline.py .gitignore
git commit -m "feat(ha4): batch baseline runner + d20 gap report with scaling sweep"
```

---

### Task 7: Isaac Sim kinematic replay (HA4 + Cuboid)

**Files:**
- Create: `example/vector_retargeting/replay_isaacsim.py`
- Create: `tests/test_replay_frames.py`

**Runs in the IsaacLab 2.3.2 environment on the dev machine** (`gjh-dev-sim-4090-2`), not the dexmachina env. The pure frame-assembly logic is unit-tested in the dexmachina env; the Isaac Sim rendering is verified visually (screenshots).

**Interfaces:**
- Consumes: a `baseline_*.npz` (Task 6) + its source cache npz.
- Produces:
  - `remap_vepfs_path(p: str) -> str` — map `/mnt/netdata/Team/...` → `/mnt/Team/...` (local→dev view).
  - `assemble_frames(cache_npz, baseline_npz, art_dof_names) -> dict` with: `root_pos` `(T,3)`, `root_quat_wxyz` `(T,4)`, `joint_pos` `(T, len(art_dof_names))` (reordered to articulation order **by name**), `obj_pos` `(T,3)`, `obj_quat_wxyz` `(T,4)`, `hand_usd`, `obj_usd` (remapped paths).
  - CLI (dev): `python replay_isaacsim.py --baseline <npz> --cache <npz> [--screenshot_dir <dir>] [--headless]`

- [ ] **Step 1: Write the module (pure helpers + Isaac Sim glue)**

`example/vector_retargeting/replay_isaacsim.py`:
```python
import argparse
from pathlib import Path

import numpy as np


def remap_vepfs_path(p: str) -> str:
    # local mount has the extra 'netdata' segment; dev machine does not.
    return p.replace("/mnt/netdata/Team/", "/mnt/Team/")


def _xyzw_to_wxyz(q):
    q = np.asarray(q)
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def _reorder_by_name(arr, src_names, dst_names):
    idx = [list(src_names).index(n) for n in dst_names]
    return np.asarray(arr)[..., idx]


def assemble_frames(cache_npz: str, baseline_npz: str, art_dof_names) -> dict:
    c = np.load(cache_npz, allow_pickle=True)
    b = np.load(baseline_npz, allow_pickle=True)
    joint_pos = _reorder_by_name(
        b["qpos"].astype(np.float64), list(b["dof_joint_names"]), list(art_dof_names)
    )
    return {
        "root_pos": c["robot_hand_root_translations"].astype(np.float64),
        "root_quat_wxyz": _xyzw_to_wxyz(c["robot_hand_root_orientations_quat_xyzw"].astype(np.float64)),
        "joint_pos": joint_pos,
        "obj_pos": c["object_translations"].astype(np.float64),
        "obj_quat_wxyz": _xyzw_to_wxyz(c["object_orientations_quat_xyzw"].astype(np.float64)),
        "hand_usd": remap_vepfs_path(str(c["robot_hand_usd_path"])),
        "obj_usd": remap_vepfs_path(str(c["object_usd_path"])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--screenshot_dir", default=None)
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    # --- Isaac Sim boot (must precede any omni/isaaclab import) ---
    from isaacsim.simulation_app import SimulationApp  # IsaacSim 2.x entrypoint
    sim_app = SimulationApp({"headless": args.headless})

    import numpy as np  # noqa
    from pxr import UsdGeom  # noqa: F401
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.prims import SingleArticulation, SingleXFormPrim

    world = World(stage_units_in_meters=1.0)
    add_reference_to_stage(usd_path="<resolved hand_usd>", prim_path="/World/HA4")
    add_reference_to_stage(usd_path="<resolved obj_usd>", prim_path="/World/Cuboid")
    hand = SingleArticulation(prim_path="/World/HA4")
    cube = SingleXFormPrim(prim_path="/World/Cuboid")
    world.reset()

    art_dof_names = hand.dof_names  # articulation joint order (by name!)
    frames = assemble_frames(args.cache, args.baseline, art_dof_names)

    T = frames["joint_pos"].shape[0]
    if args.screenshot_dir:
        Path(args.screenshot_dir).mkdir(parents=True, exist_ok=True)
    for t in range(T):
        hand.set_world_pose(position=frames["root_pos"][t], orientation=frames["root_quat_wxyz"][t])
        hand.set_joint_positions(frames["joint_pos"][t])
        cube.set_world_pose(position=frames["obj_pos"][t], orientation=frames["obj_quat_wxyz"][t])
        world.step(render=True)
        if args.screenshot_dir and t % 50 == 0:
            world.render()  # screenshot capture via viewport API; see Step 4 note
    sim_app.close()


if __name__ == "__main__":
    main()
```
> NOTE: The Isaac Sim import paths / class names (`isaacsim.core.api.World`, `SingleArticulation`, etc.) must be confirmed against the **installed IsaacLab 2.3.2** on dev — version skews exist between Isaac Sim releases. The two `add_reference_to_stage(usd_path="<resolved ...>")` placeholders are filled at runtime from `frames["hand_usd"]`/`frames["obj_usd"]` (assemble them before `world.reset()` using a cache-only pre-pass, or read paths directly from the cache npz). Keep the pure helpers (`remap_vepfs_path`, `assemble_frames`, `_reorder_by_name`, `_xyzw_to_wxyz`) unchanged — they are unit-tested.

- [ ] **Step 2: Write the failing unit test (pure helpers, runs in dexmachina env)**

`tests/test_replay_frames.py`:
```python
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
MOD = REPO / "example" / "vector_retargeting" / "replay_isaacsim.py"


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
```

- [ ] **Step 3: Run unit test (dexmachina env)**

Run: `cd $REPO && $PY -m pytest tests/test_replay_frames.py -v`
Expected: 3 PASS. (Module import must not trigger Isaac Sim — confirm the `isaacsim` imports live inside `main()`, not at module top.)

- [ ] **Step 4: Sync to dev and run the replay (visual verification)**

```bash
cd $REPO && git push origin ha4-vector-baseline
# on dev (gjh-dev-sim-4090-2), in a dedicated clone, IsaacLab 2.3.2 python:
#   git pull && <isaaclab_python> example/vector_retargeting/replay_isaacsim.py \
#     --baseline <baseline_seg01.npz> --cache <seg01 cache npz> \
#     --screenshot_dir /mnt/Team/Personal/gjh/ha4_baseline_shots --headless
```
Expected (acceptance §6-A visual): HA4 hand + Cuboid replay; fingers track plausibly, no gross penetration/jitter/misalignment. Inspect screenshots. Iterate on Isaac Sim API specifics here if imports differ.

- [ ] **Step 5: Commit**

```bash
cd $REPO
git add example/vector_retargeting/replay_isaacsim.py tests/test_replay_frames.py
git commit -m "feat(ha4): Isaac Sim kinematic replay (HA4 + Cuboid) with name-mapped joints"
```

---

## Final verification

- [ ] Run the full suite: `cd $REPO && $PY -m pytest tests/ -v` — all pass.
- [ ] Confirm `data/ha4_baseline/report.csv` + `report_rmse.png` exist and numbers are sane (acceptance §6-B).
- [ ] Confirm Isaac Sim replay screenshots look correct (acceptance §6-A visual).
- [ ] Push branch: `git push origin ha4-vector-baseline`.

## Self-Review notes (author)

- **Spec coverage:** §3 layout → T1/T2/T3; §4 config → T3; §5 data flow/3 scripts → T4/T5/T6/T7; §6-A validity → T4 (finite/limits) + T5 (tracking angle); §6-B gap → T5/T6; §7 risks: joint-order (name mapping in T5/T7), frame rotation (T4 + tracking-angle check T5), mesh package:// (T1), numpy (env), USD path remap (T7); §7 testing → tests per task. All covered.
- **Placeholders:** the two Isaac Sim `usd_path="<resolved ...>"` markers are flagged as runtime-filled and isolated from the unit-tested pure helpers; acceptable because that glue is verified visually on dev, not by pytest.
- **Type consistency:** `align_qpos_by_name` / `_reorder_by_name` signatures consistent; baseline npz keys (`qpos`,`dof_joint_names`,`scaling_factor`,`clip`) produced in T4 and consumed unchanged in T5/T6/T7.
