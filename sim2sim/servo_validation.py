"""SIMPAT stage 3: servo-level validation of BAM against PD actuator models on measured bench logs.

Every model is rolled out open loop against the recorded goal positions of the BAM identification
logs (pendulum bench, processed with ``bam.process``) and compared with the measured angle. The
models are the actuator models of the planned training conditions:

* ``bam``: BAM ``m5`` fit from ``bam-xseries/params/<servo>/m5.json``, the model the policies use.
* ``pd_tuned``: PD torque source with armature, Coulomb friction, the DC-motor torque-speed limit
  (as Isaac Lab's DCMotor actuator) and the identified command delay. Kp, Kd, armature and Coulomb friction are fitted to the torque-on
  training logs
  (what a carefully tuned Isaac Lab PD/DCMotor actuator can represent).
* ``pd_default``: the hand-picked DCMotor gains Robinion used before BAM (commit ``9ee3bfc^``),
  averaged over the joints of each servo type, armature 0.038, torque-speed saturation, no friction
  and no delay.

The firmware P gain the robot uses is 800, so the PD models are fitted and compared on the
``kp == 800`` logs. BAM's own held-out score (another kp) is reported separately because a PD model
cannot follow a change of firmware gain.

.. code-block:: bash

    .venv/bin/python -m sim2sim.servo_validation --logs xh540=../bam-xseries/logs/xh540_A \
        xm540=../bam-xseries/logs/xm540_A xm430=../bam-xseries/logs/xm430_A --out logs/simpat/stage3
    # pipeline check without measured data: BAM-generated logs with sensor noise
    .venv/bin/python -m sim2sim.servo_validation --synthetic --out logs/simpat/stage3_synthetic
"""

from __future__ import annotations

import argparse
import copy
import csv
import glob
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from bam.model import load_model
from bam.simulate import Simulator, fractional_delay_shift
from bam.trajectory import trajectories

from . import robinion_mujoco as rm

PARAMS_DIR = rm.REPO_DIR.parent / "bam-xseries" / "params"
ROBOT_KP = 800
#: Fits made for the paper (bam.fit on the same logs): m1, and m5 refitted with every kp 800 log held out.
SIMPAT_PARAMS_DIR = rm.REPO_DIR / "logs" / "simpat" / "params"

#: Servo data: torque limit [N.m], no-load speed [rad/s] (URDF / e-Manual at 14.8 V) and the
#: pre-BAM hand-picked gains (Kp [N.m/rad], Kd [N.m.s/rad]) averaged over the joints of each type.
SERVOS = {
    "xh540": dict(effort=11.7, vmax=4.817, kp=(90 + 100 + 120 + 60 + 50) / 5, kd=(2.2 + 2.5 + 3.0 + 1.5 + 1.2) / 5),
    "xm540": dict(effort=12.9, vmax=3.875, kp=(60 + 80 + 50 + 50 + 40) / 5, kd=(1.5 + 2.0 + 1.2 + 1.2 + 1.0) / 5),
    "xm430": dict(effort=4.8, vmax=5.969, kp=(25 + 15 + 15) / 3, kd=(0.6 + 0.4 + 0.4) / 3),
}
DEFAULT_ARMATURE = 0.038


# ---------------------------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------------------------
def load_logs(directory: str) -> list[dict]:
    logs = []
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        with open(path) as f:
            log = json.load(f)
        log["filename"] = os.path.basename(path)
        if "arm_mass" not in log:
            log["arm_mass"] = log.pop("arm-mass", 0.0)
        logs.append(log)
    return logs


def synthetic_logs(servo: str, rng: np.random.Generator) -> list[dict]:
    """BAM-m5 rollouts of every bench trajectory and load, with encoder-like noise (pipeline check)."""
    model = load_model(str(PARAMS_DIR / servo / "m5.json"))
    sim = Simulator(model)
    logs = []
    dt = 0.005
    for kp in (400, 800):
        for mass, length in ((0.5, 0.15), (1.0, 0.15), (1.5, 0.2)):
            for name, traj in trajectories.items():
                if name == "nothing":
                    continue
                n = int(traj.duration / dt)
                goals = [traj(k * dt) for k in range(n)]
                log = dict(dt=dt, kp=kp, vin=14.8, mass=mass, arm_mass=0.0, length=length, trajectory=name,
                           entries=[dict(position=0.0, speed=0.0, goal_position=float(g), torque_enable=bool(e),
                                         timestamp=k * dt) for k, (g, e) in enumerate(goals)])
                log["entries"][0]["position"] = float(goals[0][0])
                q, dq, _ = sim.rollout_log(log, simulate_control=True)
                for e, qi, dqi in zip(log["entries"], q, dq):
                    e["position"] = float(qi + rng.normal(0.0, 0.0015))  # ~1 encoder count
                    e["speed"] = float(dqi)
                log["filename"] = f"synthetic_{name}_kp{kp}_m{mass}.json"
                logs.append(log)
    return logs


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------
@dataclass
class PD:
    kp: float
    kd: float
    armature: float
    coulomb: float
    effort: float
    vmax: float | None  # torque-speed saturation (DCMotor); None = flat torque limit
    delay: float  # command delay [s]


def rollout_bam(model, log: dict) -> np.ndarray:
    q, _, _ = Simulator(model).rollout_log(copy.deepcopy(log), simulate_control=True)
    return np.asarray(q, dtype=float)


def rollout_pd(pd: PD, log: dict, testbench_model) -> np.ndarray:
    """Pendulum bench driven by a PD torque source, integrated like ``bam.simulate.Simulator``."""
    testbench_model.actuator.load_log(log)
    bench = testbench_model.actuator.testbench
    dt = float(log["dt"])
    entries = log["entries"]
    goal = np.array([e["goal_position"] for e in entries])
    if pd.delay > 0.0:
        goal = fractional_delay_shift(goal, pd.delay, dt)
    q = float(entries[0]["position"])
    dq = float(entries[0].get("speed", 0.0))
    out = np.empty(len(entries))
    for k, e in enumerate(entries):
        out[k] = q
        tau = 0.0
        if e["torque_enable"]:
            tau = pd.kp * (goal[k] - q) - pd.kd * dq
            hi, lo = pd.effort, -pd.effort
            if pd.vmax is not None:  # DC motor torque-speed line
                hi = min(hi, pd.effort * (1.0 - dq / pd.vmax))
                lo = max(lo, -pd.effort * (1.0 + dq / pd.vmax))
            tau = float(np.clip(tau, lo, hi))
        bias = float(bench.compute_bias(q, dq))
        inertia = float(bench.compute_mass(q, dq)) + pd.armature
        net = tau + bias
        tau_stop = inertia / dt * dq + net
        net += -math.copysign(min(abs(tau_stop), pd.coulomb), tau_stop) if tau_stop != 0.0 else 0.0
        dq = float(np.clip(dq + net / inertia * dt, -100.0, 100.0))
        q += dq * dt
    return out


def measured(log: dict) -> np.ndarray:
    return np.array([e["position"] for e in log["entries"]])


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def step_metrics(log: dict, q: np.ndarray) -> tuple[float, float] | None:
    """Delay to 10 % of the first goal step [s] and overshoot of that step [% of step], or None."""
    goal = np.array([e["goal_position"] for e in log["entries"]])
    jumps = np.flatnonzero(np.abs(np.diff(goal)) > 0.2)
    if len(jumps) == 0:
        return None
    k0 = jumps[0] + 1
    end = jumps[1] + 1 if len(jumps) > 1 else len(goal)
    q0, step = q[k0 - 1], goal[k0] - q[k0 - 1]
    prog = (q[k0:end] - q0) / step
    reach = np.flatnonzero(prog >= 0.1)
    delay = reach[0] * float(log["dt"]) if len(reach) else float("nan")
    overshoot = max(0.0, float(prog.max()) - 1.0) * 100.0
    return delay, overshoot


def fit_pd(logs: list[dict], servo: str, delay: float, testbench_model) -> PD:
    s = SERVOS[servo]

    def make(x):
        return PD(kp=math.exp(x[0]), kd=math.exp(x[1]), armature=math.exp(x[2]), coulomb=math.exp(x[3]),
                  effort=s["effort"], vmax=s["vmax"], delay=delay)

    def loss(x):
        return float(np.mean([mae(rollout_pd(make(x), log, testbench_model), measured(log)) for log in logs]))

    # Several starts (hand gains, a stiffer and a softer servo); keep the best.
    best = None
    for kp0, kd0 in ((s["kp"], s["kd"]), (2.0 * s["kp"], 2.0 * s["kd"]), (0.5 * s["kp"], 3.0 * s["kd"])):
        x0 = np.log([kp0, kd0, DEFAULT_ARMATURE, 0.1])
        res = minimize(loss, x0, method="Nelder-Mead", options=dict(maxiter=500, xatol=1e-3, fatol=1e-6))
        if best is None or res.fun < best.fun:
            best = res
    print(f"[INFO] {servo} pd_tuned train MAE {math.degrees(best.fun):.3f} deg", flush=True)
    return make(best.x)


# ---------------------------------------------------------------------------------------------
def evaluate(servo: str, logs: list[dict], out_rows: list[dict], train_fraction: float, rng,
             pd_delay: bool = True) -> dict:
    bam = load_model(str(PARAMS_DIR / servo / "m5.json"))
    delay = float(bam.command_delay.value) if pd_delay else 0.0
    robot_logs = [lg for lg in logs if lg["kp"] == ROBOT_KP and any(e["torque_enable"] for e in lg["entries"])]
    other_logs = [lg for lg in logs if lg["kp"] != ROBOT_KP and any(e["torque_enable"] for e in lg["entries"])]
    order = rng.permutation(len(robot_logs))
    n_train = max(1, int(round(train_fraction * len(robot_logs))))
    train = [robot_logs[i] for i in order[:n_train]]
    test = [robot_logs[i] for i in order[n_train:]] or train

    tb = load_model(str(PARAMS_DIR / servo / "m5.json"))  # only its testbench is used for PD rollouts
    # Fit the PD on torque-on trajectories only: a walking robot never switches its servos off, and the
    # backdriven drop of ``lift_and_drop`` would otherwise pull the gains away from the walking regime.
    pd_tuned = fit_pd([lg for lg in train if lg.get("trajectory") != "lift_and_drop"], servo, delay, tb)
    s = SERVOS[servo]
    pd_default = PD(kp=s["kp"], kd=s["kd"], armature=DEFAULT_ARMATURE, coulomb=0.0, effort=s["effort"],
                    vmax=s["vmax"], delay=0.0)
    models = {
        "bam": lambda lg: rollout_bam(bam, lg),
        "pd_tuned": lambda lg: rollout_pd(pd_tuned, lg, tb),
        "pd_default": lambda lg: rollout_pd(pd_default, lg, tb),
    }
    # BAM m1 (Coulomb + viscous only), the BAM-internal baseline, once it has been fitted.
    m1_path = SIMPAT_PARAMS_DIR / servo / "m1.json"
    if m1_path.is_file():
        bam_m1 = load_model(str(m1_path))
        models["bam_m1"] = lambda lg: rollout_bam(bam_m1, lg)
    # m5 that never saw a kp 800 log: the fair counterpart of pd_tuned, which is fitted on kp 800 logs.
    ho_path = SIMPAT_PARAMS_DIR / servo / "m5_holdout_kp800.json"
    if ho_path.is_file():
        bam_ho = load_model(str(ho_path))
        models["bam_m5_ho800"] = lambda lg: rollout_bam(bam_ho, lg)
    for split, group in (("test", test), ("other_kp", other_logs)):
        for log in group:
            meas = measured(log)
            for name, fn in models.items():
                if split == "other_kp" and not name.startswith("bam"):
                    continue
                q = fn(log)
                sm = step_metrics(log, q)
                sm_meas = step_metrics(log, meas)
                out_rows.append(dict(
                    servo=servo, split=split, model=name, log=log["filename"], trajectory=log.get("trajectory", ""),
                    kp=log["kp"], mass=log.get("mass", float("nan")), mae_deg=math.degrees(mae(q, meas)),
                    rmse_deg=math.degrees(rmse(q, meas)),
                    delay_ms=1000 * sm[0] if sm else float("nan"), meas_delay_ms=1000 * sm_meas[0] if sm_meas else float("nan"),
                    overshoot_pct=sm[1] if sm else float("nan"), meas_overshoot_pct=sm_meas[1] if sm_meas else float("nan"),
                ))
    return dict(servo=servo, n_robot_logs=len(robot_logs), n_train=len(train), n_test=len(test),
                n_other=len(other_logs), pd_tuned=pd_tuned.__dict__, pd_default=pd_default.__dict__,
                bam_delay_s=delay)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", nargs="*", default=[], help="servo=processed_log_dir, e.g. xh540=../bam-xseries/logs/xh540_A")
    parser.add_argument("--synthetic", action="store_true", help="Use BAM-generated logs (pipeline check only).")
    parser.add_argument("--train-fraction", type=float, default=0.5, help="Share of kp=800 logs used to fit pd_tuned.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pd-no-delay", action="store_true",
                        help="Fit pd_tuned without command delay (what Isaac Lab's DCMotor actuator can run).")
    parser.add_argument("--out", default="logs/simpat/stage3")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    sources = {}
    if args.synthetic:
        for servo in SERVOS:
            sources[servo] = synthetic_logs(servo, rng)
    for item in args.logs:
        servo, directory = item.split("=", 1)
        sources[servo] = load_logs(directory)
    if not sources:
        parser.error("give --logs servo=dir ... or --synthetic")

    rows: list[dict] = []
    fits = []
    for servo, logs in sources.items():
        print(f"[INFO] {servo}: {len(logs)} logs", flush=True)
        fits.append(evaluate(servo, logs, rows, args.train_fraction, rng, pd_delay=not args.pd_no_delay))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out.with_name(out.name + "_fits.json"), "w") as f:
        json.dump(fits, f, indent=2)

    lines = [f"# Stage 3: servo-level BAM vs PD ({'SYNTHETIC pipeline check' if args.synthetic else 'measured logs'})", ""]
    lines += ["Open-loop rollouts against the recorded goal positions; error = simulated − measured angle.", ""]
    lines += ["## Held-out logs at the robot's firmware gain (kp 800)", "",
              "| servo | model | logs | MAE [deg] | RMSE [deg] | step delay [ms] (measured) | overshoot [%] (measured) |",
              "|---|---|---|---|---|---|---|"]
    for servo in sources:
        for model in ("bam", "bam_m5_ho800", "bam_m1", "pd_tuned", "pd_default"):
            r = [x for x in rows if x["servo"] == servo and x["split"] == "test" and x["model"] == model]
            if not r:
                continue
            def m(key):
                v = np.array([x[key] for x in r], dtype=float)
                return np.nanmean(v) if np.any(~np.isnan(v)) else float("nan")
            lines.append(f"| {servo} | {model} | {len(r)} | {m('mae_deg'):.2f} | {m('rmse_deg'):.2f} | "
                         f"{m('delay_ms'):.1f} ({m('meas_delay_ms'):.1f}) | {m('overshoot_pct'):.1f} ({m('meas_overshoot_pct'):.1f}) |")
    lines += ["", "## Held-out kp 800 logs by trajectory: MAE [deg]", ""]
    models_present = [m for m in ("bam", "bam_m5_ho800", "bam_m1", "pd_tuned", "pd_default") if any(x["model"] == m for x in rows)]
    lines += ["| servo | trajectory | " + " | ".join(models_present) + " |", "|---|---|" + "---|" * len(models_present)]
    for servo in sources:
        for traj in sorted({x["trajectory"] for x in rows if x["servo"] == servo and x["split"] == "test"}):
            cells = []
            for model in models_present:
                r = [x["mae_deg"] for x in rows if x["servo"] == servo and x["split"] == "test" and x["model"] == model and x["trajectory"] == traj]
                cells.append(f"{np.mean(r):.2f}" if r else "-")
            lines.append(f"| {servo} | {traj} | " + " | ".join(cells) + " |")
    lines += ["", "`lift_and_drop` switches the torque off halfway (backdriven gearbox); the other trajectories keep it on."]
    lines += ["", "## BAM on the other firmware gains (PD models cannot follow a gain change): MAE [deg]", ""]
    bam_models = [m for m in ("bam", "bam_m5_ho800", "bam_m1") if any(x["model"] == m and x["split"] == "other_kp" for x in rows)]
    lines += ["| servo | kp | logs | " + " | ".join(bam_models) + " |", "|---|---|---|" + "---|" * len(bam_models)]
    for servo in sources:
        for kp in sorted({x["kp"] for x in rows if x["servo"] == servo and x["split"] == "other_kp"}):
            cells, n = [], 0
            for model in bam_models:
                r = [x["mae_deg"] for x in rows if x["servo"] == servo and x["split"] == "other_kp" and x["kp"] == kp and x["model"] == model]
                n = len(r)
                cells.append(f"{np.mean(r):.2f}")
            lines.append(f"| {servo} | {kp} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "## Held-out kp 800 logs, torque always on (lift_and_drop excluded): MAE [deg]", ""]
    lines += ["| servo | " + " | ".join(models_present) + " |", "|---|" + "---|" * len(models_present)]
    for servo in sources:
        cells = []
        for model in models_present:
            r = [x["mae_deg"] for x in rows if x["servo"] == servo and x["split"] == "test" and x["model"] == model and x["trajectory"] != "lift_and_drop"]
            cells.append(f"{np.mean(r):.2f}")
        lines.append(f"| {servo} | " + " | ".join(cells) + " |")
    lines += ["", "## Fitted / used PD parameters", "", "| servo | model | Kp | Kd | armature | Coulomb | delay [ms] |", "|---|---|---|---|---|---|---|"]
    for f_ in fits:
        for name in ("pd_tuned", "pd_default"):
            p = f_[name]
            lines.append(f"| {f_['servo']} | {name} | {p['kp']:.1f} | {p['kd']:.3f} | {p['armature']:.4f} | {p['coulomb']:.3f} | {1000 * p['delay']:.2f} |")
    md = out.with_suffix(".md")
    md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[INFO] wrote {md}, {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
