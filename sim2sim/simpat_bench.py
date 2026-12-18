"""SIMPAT stage 5: simulation throughput of the actuator models.

Steps one SIMPAT task headless with a trained policy and times the env loop. One process per
(task, num_envs) point, because Isaac Lab cannot rebuild the scene inside one process. With
``--no-rand`` every physical randomization event is removed, so tasks differ
only in their actuator model (B = BAM nominal, C/D = DCMotor PD).

    HEADLESS=1 PYTHONPATH=$PWD uv run python sim2sim/simpat_bench.py --task SIMPAT-C-TunedPD \
        --checkpoint logs/rsl_rl/robinion_velocity/<run>/model_11999.pt --num_envs 4096 --no-rand \
        --out logs/simpat/stage5/bench.csv

One CSV row is appended per call.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import robinion_gym.tasks  # noqa: F401
from sim2sim import simpat_tasks

# The push event stays: curricula look it up by name, and it is the same in every task.
RAND_EVENTS = ("foot_contact", "randomize_mass", "randomize_inertia", "randomize_actuator", "randomize_pd_friction")


def main() -> None:
    parser = argparse.ArgumentParser(description="Throughput of a SIMPAT task.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=100, help="Policy steps before timing.")
    parser.add_argument("--steps", type=int, default=500, help="Timed policy steps.")
    parser.add_argument("--no-rand", action="store_true", help="Remove the physical randomization events.")
    parser.add_argument("--out", required=True)
    add_launcher_args(parser)
    simpat_tasks.register()
    args, hydra_args = setup_preset_cli(parser)

    env_cfg, agent_cfg = resolve_task_config(args.task, args.agent, play_mode=False, overrides=hydra_args)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = 1.0e4
    removed = []
    if args.no_rand:
        for name in RAND_EVENTS:
            if getattr(env_cfg.events, name, None) is not None:
                setattr(env_cfg.events, name, None)
                removed.append(name)
    for term_cfg in vars(env_cfg.commands).values():
        if hasattr(term_cfg, "debug_vis"):
            term_cfg.debug_vis = False

    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(os.path.abspath(args.checkpoint))
        policy = runner.get_inference_policy(device=str(env.unwrapped.device))
        un = env.unwrapped
        print(f"[BENCH] task={args.task} envs={args.num_envs} removed={removed} "
              f"physics_dt={un.physics_dt} decimation={un.cfg.decimation}", flush=True)

        falls = 0
        with torch.inference_mode():
            obs = env.get_observations()
            for _ in range(args.warmup):
                obs, _, _, _ = env.step(policy(obs))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t_env = 0.0
            t_pol = 0.0
            for _ in range(args.steps):
                t0 = time.perf_counter()
                act = policy(obs)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                obs, _, dones, extras = env.step(act)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                t_pol += t1 - t0
                t_env += t2 - t1
                time_outs = extras.get("time_outs", torch.zeros_like(dones))
                falls += int((dones.bool() & ~time_outs.bool()).sum())
            mem = torch.cuda.max_memory_allocated() / 2**20

        row = {
            "task": args.task,
            "no_rand": int(args.no_rand),
            "num_envs": args.num_envs,
            "steps": args.steps,
            "env_step_ms": 1e3 * t_env / args.steps,
            "policy_ms": 1e3 * t_pol / args.steps,
            "env_steps_per_s": args.num_envs * args.steps / t_env,
            "physics_steps_per_s": args.num_envs * args.steps * un.cfg.decimation / t_env,
            "realtime_factor": args.num_envs * args.steps * un.step_dt / t_env,
            "falls": falls,
            "torch_peak_mib": mem,
            "gpu": torch.cuda.get_device_name(0),
        }
        print("[BENCH] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        new = not out.exists()
        with out.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        env.close()


if __name__ == "__main__":
    main()
