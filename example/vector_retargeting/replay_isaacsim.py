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

    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.prims import SingleArticulation, SingleXFormPrim

    world = World(stage_units_in_meters=1.0)

    _c = np.load(args.cache, allow_pickle=True)
    hand_usd = remap_vepfs_path(str(_c["robot_hand_usd_path"]))
    obj_usd = remap_vepfs_path(str(_c["object_usd_path"]))

    add_reference_to_stage(usd_path=hand_usd, prim_path="/World/HA4")
    add_reference_to_stage(usd_path=obj_usd, prim_path="/World/Cuboid")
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
