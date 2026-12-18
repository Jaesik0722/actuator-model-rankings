"""Run the open-loop fixed-base profile in plain MuJoCo with BAM, and compare it with Isaac Lab.

Runs :mod:`sim2sim.openloop_profile` on the sim2sim model with the base welded in the air, then loads
the Isaac Lab log written by :mod:`sim2sim.openloop_isaac` and reports, per joint and per profile
segment, the RMS difference between the two engines' joint angles and each engine's tracking error.
Both servo-friction settings of the MuJoCo model are run: the sim2sim default (MuJoCo's soft
friction constraint) and the stiff constraint Isaac Lab's MJWarp bridge uses.

.. code-block:: bash

    .venv/bin/python -m sim2sim.openloop_mujoco --isaac logs/sim2sim/openloop_isaac.npz \
        --out logs/sim2sim/openloop
"""

from __future__ import annotations

import argparse
import collections
import os
import re
from pathlib import Path

import mujoco
import numpy as np

from bam.model import load_model
from bam.mujoco import MujocoController

from . import openloop_profile as prof
from . import robinion_mujoco as rm
from .run_sim2sim import BAM_ERROR_GAIN, BAM_KP


def run_mujoco(stiff_servo_friction: bool) -> dict[str, np.ndarray]:
    spec = rm.build_spec(fixed_base_height=prof.BASE_HEIGHT, stiff_servo_friction=stiff_servo_friction)
    model = spec.compile()
    model.opt.timestep = prof.PHYSICS_DT
    data = mujoco.MjData(model)
    servo_names = [model.actuator(i).name for i in range(model.nu)]
    controllers = []
    for pattern, fit, _ in rm.SERVO_GROUPS.values():
        names = [n for n in servo_names if re.fullmatch(pattern, n)]
        bam = load_model(os.path.join(rm.REPO_DIR.parent, "bam-xseries", "params", fit))
        bam.actuator.kp = BAM_KP
        bam.actuator.vin = prof.VIN
        bam.actuator.error_gain = BAM_ERROR_GAIN
        bam.actuator.max_pwm = 1.0
        controllers.append(MujocoController(bam, names, model, data))

    mujoco.mj_resetData(model, data)
    hinge = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    names = [model.joint(j).name for j in hinge]
    qadr = np.array([model.jnt_qposadr[j] for j in hinge])
    for j in hinge:
        data.qpos[model.jnt_qposadr[j]] = rm.default_joint_pos(model.joint(j).name)
    mujoco.mj_forward(model, data)
    for c in controllers:
        c.reset()

    n = prof.num_steps()
    log_q = np.zeros((n + 1, len(names)))
    log_q[0] = data.qpos[qadr]
    delay: collections.deque = collections.deque(maxlen=prof.DELAY_STEPS + 1)
    for k in range(n):
        delay.append(prof.targets(k * prof.PHYSICS_DT))
        tgt = delay[0]
        for c in controllers:
            for name in c.actuator:
                c.set_q_target(name, tgt[name])
            c.update()
        mujoco.mj_step(model, data)
        log_q[k + 1] = data.qpos[qadr]
    return {"names": np.array(names), "q": log_q}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isaac", default="logs/sim2sim/openloop_isaac.npz")
    parser.add_argument("--out", default="logs/sim2sim/openloop", help="Prefix for the .md/.png/.npz outputs.")
    args = parser.parse_args()

    isaac = np.load(args.isaac)
    iname = [str(x) for x in isaac["names"]]
    n = prof.num_steps()
    t = np.arange(n + 1) * prof.PHYSICS_DT
    # Target as the servo sees it (before the delay), on the log's time base.
    tgt = {j: np.array([prof.targets(min(k, n - 1) * prof.PHYSICS_DT).get(j, np.nan) for k in range(n + 1)])
           for j in prof.REPORT_JOINTS}

    runs = {"soft": run_mujoco(False), "stiff": run_mujoco(True)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".npz"), t=t, isaac_names=isaac["names"], isaac_q=isaac["q"],
             **{f"mujoco_{k}_q": v["q"] for k, v in runs.items()}, mujoco_names=runs["soft"]["names"])

    def series(run: dict | None, joint: str) -> np.ndarray:
        if run is None:
            return isaac["q"][:, iname.index(joint)]
        return run["q"][:, list(run["names"]).index(joint)]

    def rms(x: np.ndarray) -> float:
        x = x[~np.isnan(x)]
        return float(np.sqrt(np.mean(x * x))) if len(x) else float("nan")

    lines = ["# Open-loop fixed-base comparison: Isaac Lab (Newton/MJWarp + BAM) vs MuJoCo (sim2sim + BAM)", ""]
    lines += [f"Base welded at {prof.BASE_HEIGHT} m, gravity on, {1 / prof.PHYSICS_DT:.0f} Hz, servo delay "
              f"{prof.DELAY_STEPS} steps, {prof.VIN} V, no randomization. Angles in degrees.", ""]
    lines += ["MuJoCo `soft`: sim2sim default servo friction constraint. `stiff`: the stiff friction "
              "constraint of Isaac Lab's MJWarp BAM bridge.", ""]
    lines += ["## Per joint, whole run", "",
              "| joint | RMS Isaac−MuJoCo soft | RMS Isaac−MuJoCo stiff | max abs Isaac−MuJoCo stiff | "
              "tracking RMS Isaac | tracking RMS MuJoCo stiff |", "|---|---|---|---|---|---|"]
    summary = []
    for j in prof.REPORT_JOINTS:
        qi = series(None, j)
        d_soft = qi - series(runs["soft"], j)
        d_stiff = qi - series(runs["stiff"], j)
        tr_i = qi - tgt[j]
        tr_m = series(runs["stiff"], j) - tgt[j]
        row = [rms(d_soft), rms(d_stiff), float(np.nanmax(np.abs(d_stiff))), rms(tr_i), rms(tr_m)]
        summary.append(row)
        lines.append(f"| {j.removesuffix('_joint')} | " + " | ".join(f"{np.degrees(v):.3f}" for v in row) + " |")
    s = np.array(summary)
    lines.append("| **mean** | " + " | ".join(f"**{np.degrees(v):.3f}**" for v in np.nanmean(s, axis=0)) + " |")
    lines.append("")
    lines.append("Front shin rows are passive joints (the knee bend driven through the parallelogram); "
                 "they have no target, so their tracking columns are empty.")

    lines += ["", "## Per segment (mean over joints, RMS Isaac−MuJoCo stiff)", "", "| segment | time [s] | RMS [deg] |", "|---|---|---|"]
    for t0, t1, label in prof.SEGMENTS:
        m = (t >= t0) & (t < t1)
        vals = [rms((series(None, j) - series(runs["stiff"], j))[m]) for j in prof.REPORT_JOINTS]
        lines.append(f"| {label} | {t0:.0f}–{t1:.0f} | {np.degrees(np.mean(vals)):.3f} |")

    md = out.with_suffix(".md")
    md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[INFO] wrote {md}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = ["left_hip_roll_joint", "left_hip_yaw_joint", "left_front_thigh_pitch_joint", "left_knee_pitch_joint",
            "left_ankle_pitch_joint", "left_ankle_roll_joint", "left_front_shin_pitch_joint", "left_shoulder_pitch_joint"]
    fig, axes = plt.subplots(len(show), 1, figsize=(11, 2.0 * len(show)), sharex=True)
    for ax, j in zip(axes, show):
        ax.plot(t, np.degrees(tgt[j]), color="#9aa0a6", lw=1.0, ls="--", label="target")
        ax.plot(t, np.degrees(series(None, j)), color="#1f5fbf", lw=1.4, label="Isaac Lab")
        ax.plot(t, np.degrees(series(runs["stiff"], j)), color="#d9822b", lw=1.0, label="MuJoCo (stiff)")
        ax.set_ylabel(j.removesuffix("_joint").replace("_", " "), fontsize=8)
        ax.grid(alpha=0.25)
        for t0, _, _ in prof.SEGMENTS[1:]:
            ax.axvline(t0, color="#cccccc", lw=0.6)
    axes[0].legend(loc="upper right", fontsize=8, ncol=3)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle("Fixed-base open-loop joint angles [deg]: Isaac Lab vs MuJoCo (BAM in both)")
    fig.tight_layout()
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=130)
    print(f"[INFO] wrote {png}")


if __name__ == "__main__":
    main()
