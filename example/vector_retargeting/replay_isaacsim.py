import argparse
import os
from pathlib import Path

import numpy as np

# Default cache dir on the local box; dev machine drops the 'netdata' segment.
DEFAULT_CACHE_DIR = (
    "/home/sharpa/dextercap/Assets/DexterHandObjects/replay_cache/"
    "d21_quality50_robot_root_palm_up45_v1"
)


def remap_vepfs_path(p: str) -> str:
    # The dev machine's mount drops the 'netdata' segment that the local mount has.
    return p.replace("/mnt/netdata/Team/", "/mnt/Team/")


def resolve_usd_path(p: str) -> str:
    # One cache file is replayed on both local (mount has 'netdata') and dev (no
    # 'netdata'). Prefer whichever path actually exists; fall back to the original
    # so a missing asset surfaces as a clear Isaac Sim error rather than a
    # silently-wrong path. Local home paths (e.g. the object USD) pass through.
    p = str(p)
    if os.path.exists(p):
        return p
    alt = remap_vepfs_path(p)
    if alt != p and os.path.exists(alt):
        return alt
    return p


def _xyzw_to_wxyz(q):
    q = np.asarray(q)
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def _reorder_by_name(arr, src_names, dst_names):
    idx = [list(src_names).index(n) for n in dst_names]
    return np.asarray(arr)[..., idx]


def default_cache_for(baseline_npz: str, cache_dir: str) -> str:
    # baseline file 'baseline_<clip>.npz' pairs with cache '<clip>.npz'.
    name = Path(baseline_npz).name
    if name.startswith("baseline_"):
        name = name[len("baseline_"):]
    return str(Path(cache_dir) / name)


def assemble_frames(cache_npz: str, baseline_npz: str, art_dof_names) -> dict:
    c = np.load(cache_npz, allow_pickle=True)
    b = np.load(baseline_npz, allow_pickle=True)
    # baseline qpos is in dof_joint_names order; reorder to the live articulation
    # dof order BY NAME (pinocchio alphabetical != articulation order != cache order).
    joint_pos = _reorder_by_name(
        b["qpos"].astype(np.float64), list(b["dof_joint_names"]), list(art_dof_names)
    )
    return {
        "root_pos": c["robot_hand_root_translations"].astype(np.float64),
        "root_quat_wxyz": _xyzw_to_wxyz(c["robot_hand_root_orientations_quat_xyzw"].astype(np.float64)),
        "joint_pos": joint_pos,
        "obj_pos": c["object_translations"].astype(np.float64),
        "obj_quat_wxyz": _xyzw_to_wxyz(c["object_orientations_quat_xyzw"].astype(np.float64)),
        "hand_usd": resolve_usd_path(c["robot_hand_usd_path"]),
        "obj_usd": resolve_usd_path(c["object_usd_path"]),
    }


def _disable_collisions(stage):
    # Kinematic replay: every body is teleported each frame, so contact response
    # (hand-vs-object, self-collision) only fights the commanded pose. Disable it
    # so set_joint_positions holds exactly instead of being pushed by contacts.
    from pxr import UsdPhysics

    n = 0
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
            n += 1
    return n


def _try_screenshot(path, sim_app):
    try:
        import omni.kit.viewport.utility as vp_util

        vp = vp_util.get_active_viewport()
        vp_util.capture_viewport_to_file(vp, str(path))
    except Exception as e:  # non-fatal: headless viewport may be unavailable
        print(f"[replay] screenshot failed ({e}); skipping")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--cache", default=None,
                    help="cache npz; derived from --baseline + --cache_dir if omitted")
    ap.add_argument("--cache_dir", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--max_frames", type=int, default=0, help="0 = all frames")
    ap.add_argument("--screenshot_dir", default=None)
    ap.add_argument("--screenshot_stride", type=int, default=50)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--loop", action="store_true",
                    help="replay continuously until the viewer window is closed")
    ap.add_argument("--keep_collisions", action="store_true",
                    help="keep contact response (default off: faithful kinematic pose hold)")
    ap.add_argument("--verify", action="store_true",
                    help="print readback deltas (root/joint/object) — no GUI needed")
    args = ap.parse_args()

    cache_npz = args.cache or default_cache_for(args.baseline, args.cache_dir)
    assert os.path.exists(args.baseline), f"baseline not found: {args.baseline}"
    assert os.path.exists(cache_npz), f"cache not found: {cache_npz}"

    # --- Isaac Sim boot (must precede any omni/isaacsim.core import) ---
    from isaacsim.simulation_app import SimulationApp

    sim_app = SimulationApp({"headless": args.headless})

    import isaacsim.core.utils.prims as prim_utils
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation, SingleXFormPrim
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.utils.types import ArticulationAction

    world = World(stage_units_in_meters=1.0)
    # Dome light so the hand is visible in offscreen capture / headless renders.
    prim_utils.create_prim("/World/Light", "DomeLight", attributes={"inputs:intensity": 1000.0})

    hand_usd = resolve_usd_path(str(np.load(cache_npz, allow_pickle=True)["robot_hand_usd_path"]))
    obj_usd = resolve_usd_path(str(np.load(cache_npz, allow_pickle=True)["object_usd_path"]))
    print(f"[replay] hand_usd = {hand_usd}")
    print(f"[replay] obj_usd  = {obj_usd}")

    add_reference_to_stage(usd_path=hand_usd, prim_path="/World/HA4")
    add_reference_to_stage(usd_path=obj_usd, prim_path="/World/Cuboid")
    hand = SingleArticulation(prim_path="/World/HA4")
    cube = SingleXFormPrim(prim_path="/World/Cuboid")

    if not args.keep_collisions:
        import omni.usd

        n = _disable_collisions(omni.usd.get_context().get_stage())
        print(f"[replay] disabled collision on {n} colliders (kinematic replay)")

    world.reset()
    # Kinematic replay: kill gravity so the teleported root/joints/object don't
    # drift between physics steps (we re-set every frame before stepping).
    world.get_physics_context().set_gravity(0.0)
    hand.initialize()

    art_dof_names = list(hand.dof_names)
    print(f"[replay] articulation dof ({len(art_dof_names)}): {art_dof_names}")
    frames = assemble_frames(cache_npz, args.baseline, art_dof_names)

    T = frames["joint_pos"].shape[0]
    if args.max_frames and args.max_frames > 0:
        T = min(T, args.max_frames)
    print(f"[replay] replaying {T} frames")

    # Frame the viewport camera on the hand (root poses are tiny ~0.2 m objects
    # placed at the cache's world coordinates, far from the default camera).
    from isaacsim.core.utils.viewports import set_camera_view

    target = frames["root_pos"][:T].mean(axis=0)
    set_camera_view(eye=target + np.array([0.35, 0.35, 0.25]), target=target)

    if args.screenshot_dir:
        Path(args.screenshot_dir).mkdir(parents=True, exist_ok=True)

    zero_vel = np.zeros(len(art_dof_names), dtype=np.float64)
    pass_idx = 0
    while sim_app.is_running():
        for t in range(T):
            if not sim_app.is_running():
                break
            q_t = frames["joint_pos"][t]
            hand.set_world_pose(position=frames["root_pos"][t], orientation=frames["root_quat_wxyz"][t])
            # Teleport the state AND match the drive target so the PD controller exerts
            # no restoring torque over the physics step (faithful kinematic pose hold).
            hand.set_joint_positions(q_t)
            hand.set_joint_velocities(zero_vel)
            hand.apply_action(ArticulationAction(joint_positions=q_t))
            cube.set_world_pose(position=frames["obj_pos"][t], orientation=frames["obj_quat_wxyz"][t])
            world.step(render=True)

            if args.verify and pass_idx == 0 and (t == 0 or t == T - 1):
                jp = np.asarray(hand.get_joint_positions())
                dq = float(np.rad2deg(np.abs(jp - frames["joint_pos"][t])).max())
                hp = np.asarray(hand.get_world_pose()[0])
                dh = float(np.linalg.norm(hp - frames["root_pos"][t]) * 1000.0)
                cp = np.asarray(cube.get_world_pose()[0])
                dc = float(np.linalg.norm(cp - frames["obj_pos"][t]) * 1000.0)
                print(f"[verify] t={t} max|dq|={dq:.4f} deg  root_err={dh:.3f} mm  cube_err={dc:.3f} mm")

            if args.screenshot_dir and pass_idx == 0 and t % args.screenshot_stride == 0:
                _try_screenshot(Path(args.screenshot_dir) / f"frame_{t:04d}.png", sim_app)

        pass_idx += 1
        if not args.loop:
            break

    if args.screenshot_dir:
        for _ in range(20):  # flush pending async viewport captures
            sim_app.update()

    sim_app.close()


if __name__ == "__main__":
    main()
