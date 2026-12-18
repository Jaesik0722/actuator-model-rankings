"""SIMPAT terrain test in plain MuJoCo: the stage-4 policies on a native height field (sim2sim controller).

Isaac Lab/Newton terrain contacts proved unreliable for this robot (no progress onto a 2.5 deg slope with
the Newton pipeline, falls on a flat mesh tile with MuJoCo contacts), so the terrain test runs here,
on MuJoCo's own ``hfield`` geom, with the BAM servo models at the B-world nominal (14.8 V, 1-step delay).

Terrains (same set as ``simpat_terrain.py``): flat; random bumps 0.5/1/2/3 cm (heights in 5 mm steps on a
0.15 m grid, bilinearly upsampled, as Isaac Lab's ``HfRandomUniformTerrain``); square pyramids around a
1 m platform rising (up) or falling (down) outward at 2.5/5/10 deg.

Episode: start at the centre with heading ``k * 360/episodes`` deg, settle ``--settle-s`` walking in place,
then walk forward at ``--vx`` for ``--walk-s``. Fall: base below 0.3 m above the ground under it.
Outcome from the planar distance d vs. D = vx * walk_s: success d >= 0.7 D, stuck d < 0.3 D, else partial.

Feet: ``box`` = the flat sole box of the training asset; ``mesh`` = the foot mesh (MuJoCo collides it as
its convex hull, as the Isaac ``robonionv2_meshfeet.usda`` does).

    .venv/bin/python -m sim2sim.simpat_mujoco_terrain --feet box --out logs/simpat/terrain/mujoco_terrain.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

CELL = 0.05  # height-field resolution [m]
HALF = 6.0  # half size of the height field [m]; the robot walks at most ~5 m
PLATFORM = 1.0
TERRAINS = {
    "flat": ("flat", 0.0),
    "bumps_0.5cm": ("bumps", 0.005),
    "bumps_1cm": ("bumps", 0.01),
    "bumps_2cm": ("bumps", 0.02),
    "bumps_3cm": ("bumps", 0.03),
    "up_2.5deg": ("up", 2.5),
    "up_5deg": ("up", 5.0),
    "up_10deg": ("up", 10.0),
    "down_2.5deg": ("down", 2.5),
    "down_5deg": ("down", 5.0),
    "down_10deg": ("down", 10.0),
}


def heights(name: str) -> np.ndarray:
    """Height grid [m], shape (n, n), row = y, column = x, centred on the origin."""
    kind, p = TERRAINS[name]
    n = int(round(2 * HALF / CELL)) + 1
    x = np.linspace(-HALF, HALF, n)
    X, Y = np.meshgrid(x, x)
    if kind == "flat":
        return np.zeros((n, n))
    if kind == "bumps":
        rng = np.random.default_rng(1)
        coarse_step = 0.15
        m = int(round(2 * HALF / coarse_step)) + 1
        levels = np.arange(0.0, p + 1e-9, 0.005)
        coarse = rng.choice(levels, size=(m, m))
        xc = np.linspace(-HALF, HALF, m)
        # Bilinear upsampling (separable), then keep 1 mm resolution.
        rows = np.array([np.interp(x, xc, r) for r in coarse])
        fine = np.array([np.interp(x, xc, c) for c in rows.T]).T
        return np.round(fine, 3)
    s = math.tan(math.radians(p))
    d = np.maximum(np.maximum(np.abs(X), np.abs(Y)) - PLATFORM / 2, 0.0)
    return s * d if kind == "up" else -s * d


def ground_height(h: np.ndarray, x: float, y: float) -> float:
    n = h.shape[0]
    fx = (x + HALF) / CELL
    fy = (y + HALF) / CELL
    i0 = int(np.clip(np.floor(fx), 0, n - 2))
    j0 = int(np.clip(np.floor(fy), 0, n - 2))
    tx, ty = fx - i0, fy - j0
    return float((1 - tx) * (1 - ty) * h[j0, i0] + tx * (1 - ty) * h[j0, i0 + 1]
                 + (1 - tx) * ty * h[j0 + 1, i0] + tx * ty * h[j0 + 1, i0 + 1])


def _make_builder(name: str, feet: str):
    import mujoco

    from sim2sim import robinion_mujoco as rm

    h = heights(name)

    def build_model(**kwargs):
        spec = rm.build_spec(**kwargs)
        floor = next(g for g in spec.geoms if g.name == "floor")
        floor.contype, floor.conaffinity = 0, 0
        floor.pos = [0.0, 0.0, -2.0]
        lo, hi = float(h.min()), float(h.max())
        span = max(hi - lo, 1e-4)
        n = h.shape[0]
        spec.add_hfield(name="terrain", nrow=n, ncol=n, size=[HALF, HALF, span, 0.5],
                        userdata=((h - lo) / span).flatten().tolist())
        spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain",
                                pos=[0.0, 0.0, lo], friction=[1.0, 0.005, 0.0001], material="grid")
        if feet == "mesh":
            for link in rm.FOOT_LINKS:
                for geom in spec.body(link).geoms:
                    if geom.name == f"{link}_sole":
                        geom.contype, geom.conaffinity = 0, 0
                    elif geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.group == 1:
                        geom.contype, geom.conaffinity = 1, 1
                        geom.friction = [kwargs.get("foot_friction", rm.DEFAULT_FOOT_FRICTION), 0.005, 0.0001]
        model = spec.compile()
        return model, mujoco.MjData(model)

    return build_model, h


def _episode(job: tuple) -> dict:
    import torch

    torch.set_num_threads(1)
    import mujoco

    from sim2sim import robinion_mujoco as rm
    from sim2sim.run_sim2sim import POLICY_DT, Sim2Sim

    label, ckpt, terrain, k, a = job
    builder, h = _make_builder(terrain, a["feet"])
    rm.build_model = builder  # Sim2Sim builds its model through this
    sim = Sim2Sim(ckpt, 1.0, a["delay"])
    m, d = sim.model, sim.data

    sim.reset()
    yaw = 2 * math.pi * k / a["episodes"]
    z0 = ground_height(h, 0.0, 0.0)
    # Lift the start pose so the lower sole clears the ground under it (bumps are not flat).
    d.qpos[2] += z0 + 0.01
    d.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    mujoco.mj_forward(m, d)

    fell = False

    def run(seconds: float, vx: float) -> None:
        nonlocal fell
        for _ in range(round(seconds / POLICY_DT)):
            sim.policy_step(np.array([vx, 0.0, 0.0]), False)
            if d.qpos[2] - ground_height(h, d.qpos[0], d.qpos[1]) < 0.3 or not np.all(np.isfinite(d.qpos)):
                fell = True
                return

    run(a["settle"], 0.0)
    settle_fell = fell
    start = d.qpos[:2].copy()
    if not fell:
        run(a["walk"], a["vx"])
    dist = float(np.linalg.norm(d.qpos[:2] - start)) if not fell else float("nan")
    return {"policy": label, "terrain": terrain, "k": k, "settle_fell": settle_fell, "fell": fell, "dist": dist}


def main() -> None:
    from sim2sim.simpat_policies import POLICIES, checkpoint

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feet", choices=["box", "mesh"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--vx", type=float, default=0.3)
    parser.add_argument("--settle-s", type=float, default=1.0)
    parser.add_argument("--walk-s", type=float, default=12.0)
    parser.add_argument("--episodes", type=int, default=24, help="Episodes (headings) per (policy, terrain).")
    parser.add_argument("--delay-steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--terrains", nargs="+", default=list(TERRAINS))
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    args = parser.parse_args()
    a = {"feet": args.feet, "vx": args.vx, "settle": args.settle_s, "walk": args.walk_s,
         "episodes": args.episodes, "delay": args.delay_steps}
    jobs = [(lab, checkpoint(POLICIES[lab]), t, k, a)
            for lab in args.policies for t in args.terrains for k in range(args.episodes)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = pool.map(_episode, jobs, chunksize=4)

    target = args.vx * args.walk_s
    rows = []
    for lab in args.policies:
        for t in args.terrains:
            r = [x for x in res if x["policy"] == lab and x["terrain"] == t and not x["settle_fell"]]
            nr = max(1, len(r))
            alive = [x["dist"] for x in r if not x["fell"]]
            rows.append({
                "engine": "mujoco", "feet": args.feet, "terrain": t, "policy": lab, "condition": lab[0],
                "seed": int(lab.split("-s")[1]), "episodes": len(r),
                "settle_falls": sum(x["settle_fell"] for x in res if x["policy"] == lab and x["terrain"] == t),
                "success": sum(1 for v in alive if v >= 0.7 * target) / nr,
                "fall": sum(x["fell"] for x in r) / nr,
                "stuck": sum(1 for v in alive if v < 0.3 * target) / nr,
                "partial": sum(1 for v in alive if 0.3 * target <= v < 0.7 * target) / nr,
                "mean_dist_alive": float(np.mean(alive)) if alive else float("nan"),
            })
        print(f"[MJTERRAIN] {args.feet} {lab}: " + " ".join(
            f"{x['terrain']} S{x['success']:.0%}/F{x['fall']:.0%}/X{x['stuck']:.0%}" for x in rows[-len(args.terrains):]),
            flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Per-episode rows too, so outcomes can be judged against each policy's own flat-ground distance.
    raw = out.with_name(out.stem + "_episodes.csv")
    new_raw = not raw.exists()
    with raw.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["feet", "policy", "terrain", "k", "settle_fell", "fell", "dist"])
        if new_raw:
            w.writeheader()
        for x in res:
            w.writerow({"feet": args.feet, **x})
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
