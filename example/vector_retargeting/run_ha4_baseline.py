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
    if limit is not None:
        clips = clips[:limit]
    if not clips:
        raise SystemExit(f"no *_ha4_contact.npz files found in {cache_dir}")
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
    plt.close(fig)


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
