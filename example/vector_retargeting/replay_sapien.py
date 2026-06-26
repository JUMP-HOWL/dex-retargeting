"""
Real-time SAPIEN viewer for HA4 baseline retargeting results.

Usage (live viewer — run this yourself):
    cd /home/sharpa/dex-retargeting
    export PY=/home/sharpa/miniconda3/envs/sharpa_tac_rl/bin/python
    $PY example/vector_retargeting/replay_sapien.py \
        --baseline example/vector_retargeting/data/ha4_baseline/baseline_segment_01_rank01_Cuboid_02_3100_3799_ha4_contact.npz \
        --cache /home/sharpa/dextercap/Assets/DexterHandObjects/replay_cache/d21_quality50_robot_root_palm_up45_v1/segment_01_rank01_Cuboid_02_3100_3799_ha4_contact.npz

Usage (headless smoke test / record mp4):
    $PY example/vector_retargeting/replay_sapien.py --headless --frames 30 \
        --baseline ... --cache ... --record /tmp/ha4_smoke.mp4

Argparse flags:
    --baseline   (required) path to baseline npz with qpos (T,22) + dof_joint_names
    --cache      (required) path to replay cache npz with object/hand poses + fps
    --fps        playback FPS (default: from cache)
    --no-loop    stop after one pass of the trajectory (viewer mode; default loops)
    --headless   offscreen only — do NOT open a window; renders via camera
    --record     path to output mp4 (works with or without --headless)
    --frames     limit number of frames (smoke-test shortcut)
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import sapien
from sapien.asset import create_dome_envmap
from sapien.utils import Viewer

# ---------------------------------------------------------------------------
# URDF path — relative to this file
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_HA4_URDF = _REPO_ROOT / "robots" / "sharpa_ha4" / "left_sharpa_wave_with_wrist.urdf"


# ---------------------------------------------------------------------------
# Quaternion helpers
# ---------------------------------------------------------------------------
def xyzw_to_wxyz(q_xyzw):
    """Convert quaternion (x,y,z,w) → (w,x,y,z) for sapien.Pose."""
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    return [w, x, y, z]


def look_at_wxyz(eye, target, world_up=(0, 0, 1)):
    """
    Compute a wxyz quaternion that orients an object so its local +x axis
    points from *eye* toward *target*.  (SAPIEN 3 camera convention: looks
    along local +x.)
    """
    eye = np.asarray(eye, float)
    target = np.asarray(target, float)
    up = np.asarray(world_up, float)

    fwd = target - eye
    fwd_norm = np.linalg.norm(fwd)
    if fwd_norm < 1e-8:
        return [1.0, 0.0, 0.0, 0.0]  # identity
    fwd = fwd / fwd_norm

    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)

    up_actual = np.cross(right, fwd)  # corrected up (camera local +z)
    up_actual = up_actual / np.linalg.norm(up_actual)

    # Rotation matrix: columns = new x, y, z in world frame
    rot = np.stack([fwd, right, up_actual], axis=1)  # 3×3

    # Rotation matrix → quaternion (wxyz)
    trace = rot[0, 0] + rot[1, 1] + rot[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (rot[2, 1] - rot[1, 2]) * s
        y = (rot[0, 2] - rot[2, 0]) * s
        z = (rot[1, 0] - rot[0, 1]) * s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z])
    q /= np.linalg.norm(q)
    return q.tolist()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="SAPIEN real-time viewer for HA4 baseline retargeting"
    )
    parser.add_argument("--baseline", required=True,
                        help="Baseline npz: qpos (T,22) + dof_joint_names")
    parser.add_argument("--cache", required=True,
                        help="Replay cache npz: object/hand poses + fps")
    parser.add_argument("--fps", type=float, default=None,
                        help="Playback FPS (default: from cache 'fps' key)")
    parser.add_argument("--no-loop", action="store_true",
                        help="Stop after one trajectory pass (viewer mode)")
    parser.add_argument("--headless", action="store_true",
                        help="Offscreen render only; do NOT open a window")
    parser.add_argument("--record", type=str, default=None,
                        help="Write output mp4 to this path")
    parser.add_argument("--frames", type=int, default=None,
                        help="Limit total frames rendered (smoke-test shortcut)")
    args = parser.parse_args()

    loop = not args.no_loop

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    baseline = np.load(args.baseline, allow_pickle=True)
    qpos_all = np.array(baseline["qpos"])           # (T, 22) float
    dof_joint_names = [str(x) for x in baseline["dof_joint_names"]]

    cache = np.load(args.cache, allow_pickle=True)
    fps = float(args.fps) if args.fps is not None else float(cache["fps"])
    obj_size = np.array(cache["object_size"], dtype=float)          # (3,)
    obj_trans = np.array(cache["object_translations"], dtype=float)  # (T,3)
    obj_quat_xyzw = np.array(cache["object_orientations_quat_xyzw"], dtype=float)  # (T,4)
    hand_trans = np.array(cache["robot_hand_root_translations"], dtype=float)       # (T,3)
    hand_quat_xyzw = np.array(cache["robot_hand_root_orientations_quat_xyzw"], dtype=float)  # (T,4)

    T_total = qpos_all.shape[0]
    T = T_total if args.frames is None else min(T_total, args.frames)

    # ------------------------------------------------------------------
    # SAPIEN scene setup  (mirrors show_realtime_retargeting.py)
    # ------------------------------------------------------------------
    sapien.render.set_viewer_shader_dir("default")
    sapien.render.set_camera_shader_dir("default")

    scene = sapien.Scene()

    # Ground
    ground_mat = sapien.render.RenderMaterial()
    ground_mat.base_color = [0.06, 0.08, 0.12, 1]
    ground_mat.metallic = 0.0
    ground_mat.roughness = 0.9
    ground_mat.specular = 0.8
    scene.add_ground(-0.2, render_material=ground_mat, render_half_size=[1000, 1000])

    # Lighting
    scene.add_directional_light(np.array([1, 1, -1]), np.array([3, 3, 3]))
    scene.add_point_light(np.array([2, 2, 2]), np.array([2, 2, 2]), shadow=False)
    scene.add_point_light(np.array([2, -2, 2]), np.array([2, 2, 2]), shadow=False)
    scene.set_environment_map(
        create_dome_envmap(sky_color=[0.2, 0.2, 0.2], ground_color=[0.2, 0.2, 0.2])
    )
    scene.add_area_light_for_ray_tracing(
        sapien.Pose([2, 1, 2], [0.707, 0, 0.707, 0]), np.array([1, 1, 1]), 5, 5
    )

    # ------------------------------------------------------------------
    # Robot (HA4 URDF)
    # ------------------------------------------------------------------
    loader = scene.create_urdf_loader()
    loader.load_multiple_collisions_from_file = True
    robot = loader.load(str(_HA4_URDF))

    # ------------------------------------------------------------------
    # Cube actor
    # ------------------------------------------------------------------
    half_size = (obj_size / 2.0).tolist()
    cube_mat = sapien.render.RenderMaterial()
    cube_mat.base_color = [0.85, 0.35, 0.10, 1.0]   # orange-red, easy to see
    cube_mat.metallic = 0.05
    cube_mat.roughness = 0.45
    cube_mat.specular = 0.6
    builder = scene.create_actor_builder()
    builder.add_box_visual(half_size=half_size, material=cube_mat)
    cube = builder.build_kinematic(name="cube")

    # ------------------------------------------------------------------
    # Camera — 3/4 angle, ~0.55 m from hand-centre, looking palm-up pose
    # The hand root is at origin; object hovers ~13-15 cm above.
    # ------------------------------------------------------------------
    cam_eye = [0.22, -0.45, 0.30]
    cam_target = [0.0, 0.025, 0.135]   # approx hand+cube centroid
    cam_quat_wxyz = look_at_wxyz(cam_eye, cam_target)
    cam = scene.add_camera(
        name="main_cam", width=960, height=720, fovy=1.0, near=0.05, far=5.0
    )
    cam.set_local_pose(sapien.Pose(cam_eye, cam_quat_wxyz))

    # ------------------------------------------------------------------
    # Name-map: dof_joint_names → sapien active-joint order
    #
    #   sapien_order[i] holds the sapien joint names in sapien's own order.
    #   baseline_to_sapien[i] = index in dof_joint_names of sapien_order[i]
    #   So: qpos_sapien = qpos_baseline[baseline_to_sapien]
    # ------------------------------------------------------------------
    sapien_joint_names = [j.get_name() for j in robot.get_active_joints()]
    missing = [n for n in sapien_joint_names if n not in dof_joint_names]
    if missing:
        raise ValueError(
            f"URDF active joints not found in baseline dof_joint_names: {missing}\n"
            f"Available baseline joints: {dof_joint_names}"
        )
    baseline_to_sapien = np.array(
        [dof_joint_names.index(name) for name in sapien_joint_names], dtype=int
    )
    print(f"[replay_sapien] Loaded {len(sapien_joint_names)} active joints, T={T_total} frames, fps={fps}")
    print(f"[replay_sapien] Object half-size: {half_size}")

    # ------------------------------------------------------------------
    # Video recorder (optional)
    # ------------------------------------------------------------------
    writer = None
    if args.record:
        out_path = Path(args.record)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (cam.get_width(), cam.get_height()),
        )
        print(f"[replay_sapien] Recording to {out_path}")

    # ------------------------------------------------------------------
    # Per-frame pose setter
    # ------------------------------------------------------------------
    def set_frame(t):
        idx = int(t) % T_total
        # Robot root pose  (xyzw → wxyz)
        robot.set_pose(sapien.Pose(
            hand_trans[idx].tolist(),
            xyzw_to_wxyz(hand_quat_xyzw[idx])
        ))
        # Joint positions re-ordered to sapien active-joint order
        robot.set_qpos(qpos_all[idx][baseline_to_sapien])
        # Cube pose
        cube.set_pose(sapien.Pose(
            obj_trans[idx].tolist(),
            xyzw_to_wxyz(obj_quat_xyzw[idx])
        ))

    # ------------------------------------------------------------------
    # Render: headless path
    # ------------------------------------------------------------------
    if args.headless:
        print(f"[replay_sapien] Headless: rendering {T} frames ...")
        for t in range(T):
            set_frame(t)
            scene.update_render()
            cam.take_picture()
            if writer is not None:
                rgb = cam.get_picture("Color")[..., :3]
                rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
                writer.write(rgb[..., ::-1])  # RGB→BGR for OpenCV
        if writer is not None:
            writer.release()
            rec = Path(args.record)
            print(f"[replay_sapien] Saved {args.record} ({rec.stat().st_size / 1024:.1f} KB)")
        else:
            print(f"[replay_sapien] Headless done ({T} frames, no output file).")
        scene = None
        return

    # ------------------------------------------------------------------
    # Render: real-time viewer path
    # ------------------------------------------------------------------
    viewer = Viewer()
    viewer.set_scene(scene)
    viewer.control_window.show_origin_frame = False
    viewer.control_window.move_speed = 0.01
    viewer.control_window.toggle_camera_lines(False)
    viewer.set_camera_pose(cam.get_local_pose())

    print("[replay_sapien] Viewer open — press Q or close the window to quit.")

    frame_dt = 1.0 / fps
    t = 0
    t_start = time.monotonic()

    while not viewer.closed:
        set_frame(t)

        if writer is not None:
            scene.update_render()
            cam.take_picture()
            rgb = cam.get_picture("Color")[..., :3]
            rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            writer.write(rgb[..., ::-1])

        viewer.render()

        t += 1
        if t >= T:
            if loop:
                t = 0
                t_start = time.monotonic()  # reset pacing clock on loop
            else:
                break

        # Pace to target FPS
        expected_wall = t * frame_dt
        elapsed = time.monotonic() - t_start
        sleep_dur = expected_wall - elapsed
        if sleep_dur > 0.002:
            time.sleep(sleep_dur)

    if writer is not None:
        writer.release()
        rec = Path(args.record)
        print(f"[replay_sapien] Saved {args.record} ({rec.stat().st_size / 1024:.1f} KB)")

    scene = None
    print("[replay_sapien] Done.")


if __name__ == "__main__":
    main()
