"""SIMPAT cross-evaluation in MuJoCo: the Isaac Lab protocol of ``simpat_sweep.py`` with the sim2sim controller.

Each policy runs one episode per (command, push direction): 6 commands x 8 directions = 48 episodes.
Episode: settle 2 s, measure tracking 8 s, push 0.2 s with base velocity change ``--push-dv``
(every body gets its mass x dv / 0.2 s, as in Isaac Lab), recover 4 s. Fall = base height below 0.3 m.
World: plain MuJoCo with the BAM servo models at the B-world nominal (14.8 V, foot friction 1.0,
1-step command delay unless ``--delay-steps`` says otherwise).

    .venv/bin/python -m sim2sim.simpat_mujoco_eval --out logs/simpat/crosseval/mujoco.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

COMMANDS = [(0.4, 0.0, 0.0, 1.0), (-0.3, 0.0, 0.0, 1.0), (0.0, 0.15, 0.0, 1.0), (0.0, 0.0, 0.5, 1.0),
            (0.3, 0.0, 0.3, 1.0), (0.0, 0.0, 0.0, 0.0)]
COMMAND_NAMES = ["fwd", "back", "left", "turn", "fwd_turn", "stand"]


def _yaw(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _episode(job: tuple) -> dict:
    import torch

    torch.set_num_threads(1)
    from sim2sim.run_sim2sim import POLICY_DT, Sim2Sim

    label, ckpt, ci, di, args = job
    sim = Sim2Sim(ckpt, args["friction"], args["delay"])
    sim.reset()
    d = sim.data
    vx, vy, wz, walk = COMMANDS[ci]
    cmd = np.array([vx, vy, wz])
    stand = walk == 0.0
    fell_walk = fell = False
    twist = []

    def run(seconds: float, measure: bool) -> None:
        nonlocal fell
        for _ in range(round(seconds / POLICY_DT)):
            sim.policy_step(cmd, stand)
            if d.qpos[2] < 0.3:
                fell = True
            if fell:
                return
            if measure:
                yaw = _yaw(d.qpos[3:7])
                c, s = math.cos(yaw), math.sin(yaw)
                twist.append([c * d.qvel[0] + s * d.qvel[1], -s * d.qvel[0] + c * d.qvel[1], d.qvel[5]])

    run(args["settle"], False)
    if not fell:
        run(args["measure"], True)
    fell_walk = fell
    if not fell:
        ang = _yaw(d.qpos[3:7]) + di * math.pi / 4
        # As in Isaac Lab: every body gets body_mass * dv / 0.2 s (same net impulse, no extra torque).
        # physics_step rewrites the root row from push_force, so the root's share goes there.
        acc = args["push_dv"] / 0.2 * np.array([math.cos(ang), math.sin(ang), 0.0])
        sim.data.xfrc_applied[:, :3] = sim.model.body_mass[:, None] * acc
        sim.push_force = sim.model.body_mass[sim.root] * acc
        sim.push_left = 0.2
        run(0.2, False)
        sim.data.xfrc_applied[:, :3] = 0.0
        run(args["recover"], False)
    t = np.mean(twist, axis=0) if twist else np.full(3, np.nan)
    return {"policy": label, "cmd": ci, "dir": di, "fell_walk": fell_walk, "fell": fell,
            "vx": t[0], "vy": t[1], "wz": t[2]}


def main() -> None:
    from sim2sim.simpat_policies import POLICIES, checkpoint

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--push-dv", type=float, default=0.5)
    parser.add_argument("--friction", type=float, default=1.0)
    parser.add_argument("--delay-steps", type=int, default=1)
    parser.add_argument("--settle-s", type=float, default=2.0)
    parser.add_argument("--measure-s", type=float, default=8.0)
    parser.add_argument("--recover-s", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    args = parser.parse_args()
    a = {"friction": args.friction, "delay": args.delay_steps, "push_dv": args.push_dv,
         "settle": args.settle_s, "measure": args.measure_s, "recover": args.recover_s}
    jobs = [(lab, checkpoint(POLICIES[lab]), ci, di, a)
            for lab in args.policies for ci in range(len(COMMANDS)) for di in range(8)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = pool.map(_episode, jobs, chunksize=2)

    rows = []
    for lab in args.policies:
        r = [x for x in res if x["policy"] == lab]
        pre_ok = [x for x in r if not x["fell_walk"]]
        walk_ok = [x for x in pre_ok if COMMANDS[x["cmd"]][3] > 0]
        err = np.array([[abs(x[k] - COMMANDS[x["cmd"]][i]) for i, k in enumerate(("vx", "vy", "wz"))] for x in walk_ok])
        row = {"world": "MuJoCo", "push_dv": args.push_dv, "policy": lab, "condition": lab[0],
               "seed": int(lab.split("-s")[1]), "episodes": len(r),
               "fall_walk": float(np.mean([x["fell_walk"] for x in r])),
               "fall_push": float(np.mean([x["fell"] for x in pre_ok])) if pre_ok else float("nan"),
               "fall_total": float(np.mean([x["fell"] for x in r])),
               "err_vx": float(err[:, 0].mean()) if len(err) else float("nan"),
               "err_vy": float(err[:, 1].mean()) if len(err) else float("nan"),
               "err_wz": float(err[:, 2].mean()) if len(err) else float("nan")}
        for j, name in enumerate(COMMAND_NAMES):
            g = [x for x in pre_ok if x["cmd"] == j]
            row[f"vx_{name}"] = float(np.mean([x["vx"] for x in g])) if g else float("nan")
            row[f"wz_{name}"] = float(np.mean([x["wz"] for x in g])) if g else float("nan")
        rows.append(row)
        print(f"[MUJOCO] push {args.push_dv} {lab}: fall walk {row['fall_walk']:.1%} push {row['fall_push']:.1%} "
              f"err vx {row['err_vx']:.3f} vy {row['err_vy']:.3f} wz {row['err_wz']:.3f}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
