"""SIMPAT stage 5: one-at-a-time sensitivity of the stage-4 policies in the BAM reference world.

The reference world is condition B (BAM m5 at nominal: 14.8 V, 1-step command delay, no physical
randomization). One call evaluates every given policy at one parameter setting. The robots are
split evenly between the policies, so all policies see the same world in the same process.

Protocol per robot (50 Hz policy steps):

1. settle  ``--settle-s`` with its command,
2. measure ``--measure-s``: mean base twist vs. command (tracking),
3. push    once with base velocity change ``--push-dv`` (default 0.5, training cap 0.35) for 0.2 s, direction spread over robots,
4. recover ``--recover-s``.

Commands cycle over the robots of each policy: forward 0.4, backward 0.3, left 0.15, turn 0.5,
forward 0.3 + turn 0.3, and stand. A robot that hits a termination counts as fallen.

Parameters (``--param`` / ``--value``):

=========  ==========================================================  ========
nominal    reference world                                              -
friction   foot sliding friction (all foot shapes)                      1.0
solref     foot contact time constant [s] (damping ratio 1)             asset
mass       scale of every body mass (inertia unchanged)                 1.0
kp         BAM firmware gain scale                                      1.0
gearfric   BAM gearbox friction scale                                   1.0
vin        BAM supply voltage [V]                                       14.8
delay      BAM command delay [physics steps of 2.5 ms]                  1
rate       physics rate [Hz]; policy stays 50 Hz, delay kept ~2.75 ms   400
push       push size [m/s] in the reference world                       0.5
m1         BAM m1 fit (no Stribeck/load-dependent friction; value unused) m5
pddelay    PD command delay [physics steps]; C/D/E worlds only           0
=========  ==========================================================  ========

    HEADLESS=1 PYTHONPATH=$PWD uv run python sim2sim/simpat_sweep.py --param vin --value 16.8 \
        --out logs/simpat/stage5/sweep.csv

One CSV row per policy is appended.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from pathlib import Path

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import robinion_gym.tasks  # noqa: F401
from sim2sim import simpat_tasks

REF_TASK = "SIMPAT-B-BamNoRand"
#: Evaluation world (``--world``) -> task. A/C/D keep their physical randomization, sampled per robot at reset.
WORLDS = {c: t for t, c in ((t, t[7]) for t in simpat_tasks.TASKS)}
RUN_DIR = "logs/rsl_rl/robinion_velocity"
#: Policy label -> run directory glob. A-s42 is the v0.7 run.
POLICIES = {"A-s42": "*_v0.7-torso-fixed"} | {
    f"{c}-s{s}": f"*_simpat-{c}-s{s}" for c in "ABCDE" for s in (42, 43, 44) if (c, s) != ("A", 42)
}
COMMANDS = [  # (vx, vy, wz, walk)
    (0.4, 0.0, 0.0, 1.0),
    (-0.3, 0.0, 0.0, 1.0),
    (0.0, 0.15, 0.0, 1.0),
    (0.0, 0.0, 0.5, 1.0),
    (0.3, 0.0, 0.3, 1.0),
    (0.0, 0.0, 0.0, 0.0),
]
COMMAND_NAMES = ["fwd", "back", "left", "turn", "fwd_turn", "stand"]


def _checkpoint(pattern: str) -> str:
    runs = sorted(glob.glob(os.path.join(RUN_DIR, pattern)))
    if len(runs) != 1:
        raise FileNotFoundError(f"{pattern}: expected one run, found {runs}")
    return os.path.join(runs[0], "model_11999.pt")


def _configure(env_cfg, param: str, value: float) -> None:
    """Apply settings that must be in the config before the scene is built."""
    bam = [a for a in env_cfg.scene.robot.actuators.values() if hasattr(a, "min_delay")]
    if param == "vin":
        for a in bam:
            a.vin = value
    elif param == "delay":
        for a in bam:
            a.min_delay = a.max_delay = int(value)
    elif param == "m1":
        import json

        from isaaclab.actuators import BamMotorCfg

        servo = {"legs": "xh540", "xm540": "xm540", "xm430": "xm430"}
        for name, a in env_cfg.scene.robot.actuators.items():
            if not hasattr(a, "min_delay"):
                continue
            d = json.loads(Path(f"logs/simpat/params/{servo[name]}/m1.json").read_text())
            assert d["model"] == "m1"
            a.motor = BamMotorCfg(model="m1", kt=d["kt"], resistance=d["R"], error_gain=a.motor.error_gain,
                                  max_pwm=a.motor.max_pwm, max_current=a.motor.max_current,
                                  friction_base=d["friction_base"], friction_viscous=d["friction_viscous"])
            a.armature = {k: d["armature"] for k in a.armature} if isinstance(a.armature, dict) else d["armature"]
    elif param == "pddelay":
        from sim2sim.simpat_tasks import DelayedDCMotorCfg

        acts = env_cfg.scene.robot.actuators
        for name, a in list(acts.items()):
            if type(a).__name__ == "DCMotorCfg":
                acts[name] = DelayedDCMotorCfg(**{k: getattr(a, k) for k in a.__dataclass_fields__
                                                 if k != "class_type"}, min_delay=int(value), max_delay=int(value))
    elif param == "rate":
        dt = 1.0 / value
        dec = round(value / 50.0)
        env_cfg.sim.dt = dt
        env_cfg.decimation = dec
        env_cfg.sim.render_interval = dec
        env_cfg.scene.contact_forces.update_period = dt
        env_cfg.scene.leg_contact.update_period = dt
        steps = max(1, round(0.00275 / dt))
        for a in bam:
            a.min_delay = a.max_delay = steps


def _apply_runtime(env, param: str, value: float) -> None:
    """Apply settings that are written into the built model."""
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    from robinion_gym.tasks.velocity import mdp

    un = env.unwrapped
    if param in ("friction", "solref"):
        cfg = EventTermCfg(func=mdp.randomize_foot_contact, mode="startup",
                           params={"asset_cfg": SceneEntityCfg("robot", body_names=".*foot.*")})
        cfg.params["asset_cfg"].resolve(un.scene)
        term = mdp.randomize_foot_contact(cfg, un)
        idx = term._shape_indices.to(un.device)
        if param == "friction":
            term._mu[:, idx] = value
        else:
            kd = 2.0 / value
            term._kd[:, idx] = kd
            term._ke[:, idx] = (kd / 2.0) ** 2
        from newton import ModelFlags

        un.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
    elif param == "mass":
        import isaaclab.envs.mdp as base_mdp

        params = {"asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                  "mass_distribution_params": (value, value), "operation": "scale", "recompute_inertia": False}
        params["asset_cfg"].resolve(un.scene)
        cfg = EventTermCfg(func=base_mdp.randomize_rigid_body_mass, mode="startup", params=params)
        base_mdp.randomize_rigid_body_mass(cfg, un)(un, None, **params)
    elif param in ("kp", "gearfric"):
        cfg = EventTermCfg(func=mdp.randomize_bam_actuator, mode="startup",
                           params={"asset_cfg": SceneEntityCfg("robot")})
        cfg.params["asset_cfg"].resolve(un.scene)
        term = mdp.randomize_bam_actuator(cfg, un)
        kp = (value, value) if param == "kp" else (1.0, 1.0)
        fr = (value, value) if param == "gearfric" else (1.0, 1.0)
        term(un, None, cfg.params["asset_cfg"], kp, (1.0, 1.0), fr)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-at-a-time sensitivity of the SIMPAT policies.")
    parser.add_argument("--param", required=True,
                        choices=["nominal", "friction", "solref", "mass", "kp", "gearfric", "vin", "delay", "rate", "push",
                                 "m1", "pddelay"])
    parser.add_argument("--value", type=float, default=float("nan"))
    parser.add_argument("--world", choices=list("ABCDE"), default="B",
                        help="Evaluation world (cross-evaluation). Parameter sweeps assume B.")
    parser.add_argument("--envs-per-policy", type=int, default=240)
    parser.add_argument("--settle-s", type=float, default=2.0)
    parser.add_argument("--measure-s", type=float, default=8.0)
    parser.add_argument("--push-dv", type=float, default=0.5,
                        help="Push size [m/s]; above the 0.35 training cap so falls separate the policies.")
    parser.add_argument("--recover-s", type=float, default=4.0)
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    parser.add_argument("--out", required=True)
    add_launcher_args(parser)
    simpat_tasks.register()
    args, hydra_args = setup_preset_cli(parser)

    if args.param == "push":
        args.push_dv = args.value
    task = WORLDS[args.world]
    if args.param == "pddelay":
        if args.world not in "CDE":
            raise SystemExit("pddelay needs a PD world (C, D or E)")
    elif args.world != "B" and args.param not in ("nominal", "push"):
        raise SystemExit("parameter sweeps are defined for the B world only")
    labels = args.policies
    n_pol = len(labels)
    n = n_pol * args.envs_per_policy
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=False,
                                             overrides=hydra_args)
    env_cfg.scene.num_envs = n
    env_cfg.episode_length_s = 1.0e4
    env_cfg.rewards = None
    env_cfg.curriculum = None
    # Keep the push event (the command term looks it up) but never let it shove; the script pushes.
    env_cfg.events.push_robot.params["velocity_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
    for term_cfg in vars(env_cfg.commands).values():
        if hasattr(term_cfg, "debug_vis"):
            term_cfg.debug_vis = False
    _configure(env_cfg, args.param, args.value)

    with launch_simulation(env_cfg, args):
        env = gym.make(task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        un = env.unwrapped
        dev = un.device
        policies = []
        for lab in labels:
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
            runner.load(os.path.abspath(_checkpoint(POLICIES[lab])))
            policies.append(runner.get_inference_policy(device=str(dev)))
        _apply_runtime(env, args.param, args.value)
        robot = un.scene["robot"]
        vel_term = un.command_manager.get_term("base_velocity")
        gait_term = un.command_manager.get_term("gait_mode")
        body_mass = robot.data.body_mass.torch.clone()
        dt = un.step_dt
        print(f"[SWEEP] world={args.world} param={args.param} value={args.value} robots={n} policies={labels} "
              f"physics_dt={un.physics_dt} decimation={un.cfg.decimation} "
              f"mass={float(body_mass[0].sum()):.3f} kg", flush=True)

        pol_id = torch.arange(n, device=dev) // args.envs_per_policy
        local = torch.arange(n, device=dev) % args.envs_per_policy
        cmd_id = local % len(COMMANDS)
        table = torch.tensor(COMMANDS, device=dev)[cmd_id]
        cmd, walk = table[:, :3], table[:, 3]
        # Push directions spread over each command group (8 directions relative to heading).
        rel_angle = ((local // len(COMMANDS)) % 8).float() * (math.pi / 4)

        def write_commands() -> None:
            gait_term._command[:, 0] = walk
            gait_term.time_left[:] = 1.0e9
            vel_term.vel_command_b[:] = cmd
            vel_term.time_left[:] = 1.0e9
            vel_term._zero_vel_env[:] = False

        def set_push(direction: torch.Tensor | None) -> None:
            forces = torch.zeros(n, body_mass.shape[1], 3, device=dev)
            if direction is not None:
                forces[:, :, :2] = body_mass.unsqueeze(-1) * (args.push_dv / 0.2) * direction[:, None, :]
            robot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=forces, torques=torch.zeros_like(forces), body_ids=None,
                env_ids=torch.arange(n, dtype=torch.int32, device=dev), is_global=True)

        fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        twist_sum = torch.zeros(n, 3, device=dev)
        upright = torch.zeros(n, device=dev)
        fallen_pre_push = None

        def run(steps: int, measure: bool) -> None:
            nonlocal obs
            for _ in range(steps):
                write_commands()
                actions = torch.zeros(n, un.action_manager.total_action_dim, device=dev)
                for i, pol in enumerate(policies):
                    m = pol_id == i
                    actions[m] = pol(obs[m])
                obs, _, dones, extras = env.step(actions)
                time_outs = extras.get("time_outs", torch.zeros_like(dones))
                fallen.__ior__(dones.bool() & ~time_outs.bool())
                if measure:
                    ok = ~fallen
                    twist = torch.cat([robot.data.root_lin_vel_b.torch[:, :2],
                                       robot.data.root_ang_vel_b.torch[:, 2:3]], dim=1)
                    twist_sum[ok] += twist[ok]
                    upright.add_(ok.float())

        with torch.inference_mode():
            env.reset()
            write_commands()
            obs = env.get_observations()
            run(round(args.settle_s / dt), False)
            run(round(args.measure_s / dt), True)
            fallen_pre_push = fallen.clone()
            ang = robot.data.heading_w.torch + rel_angle
            set_push(torch.stack([torch.cos(ang), torch.sin(ang)], dim=1))
            run(round(0.2 / dt), False)
            set_push(None)
            run(round(args.recover_s / dt), False)

        mean_twist = twist_sum / upright.clamp(min=1).unsqueeze(1)
        err = (mean_twist - cmd).abs()
        rows = []
        for i, lab in enumerate(labels):
            m = pol_id == i
            ok = m & ~fallen_pre_push
            walk_ok = ok & (walk > 0)
            pushed = m & ~fallen_pre_push
            row = {
                "world": args.world,
                "param": args.param,
                "value": args.value,
                "push_dv": args.push_dv,
                "policy": lab,
                "condition": lab[0],
                "seed": int(lab.split("-s")[1]),
                "robots": int(m.sum()),
                "fall_walk": float(fallen_pre_push[m].float().mean()),
                "fall_push": float((fallen & pushed).sum()) / max(1, int(pushed.sum())),
                "fall_total": float(fallen[m].float().mean()),
                "err_vx": float(err[walk_ok, 0].mean()) if walk_ok.any() else float("nan"),
                "err_vy": float(err[walk_ok, 1].mean()) if walk_ok.any() else float("nan"),
                "err_wz": float(err[walk_ok, 2].mean()) if walk_ok.any() else float("nan"),
            }
            for j, name in enumerate(COMMAND_NAMES):
                g = ok & (cmd_id == j)
                row[f"vx_{name}"] = float(mean_twist[g, 0].mean()) if g.any() else float("nan")
                row[f"wz_{name}"] = float(mean_twist[g, 2].mean()) if g.any() else float("nan")
            rows.append(row)
            print(f"[SWEEP] {args.param}={args.value} {lab}: fall walk {row['fall_walk']:.1%} "
                  f"push {row['fall_push']:.1%}  err vx {row['err_vx']:.3f} vy {row['err_vy']:.3f} "
                  f"wz {row['err_wz']:.3f}", flush=True)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        new = not out.exists()
        with out.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        env.close()


if __name__ == "__main__":
    main()
