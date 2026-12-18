"""Save the MuJoCo model that Isaac Lab (Newton/MJWarp) builds for a Robinion task as MJCF.

The training never reads an MJCF: Newton converts the USD into a MuJoCo model in memory. This script
asks the MJWarp solver to write that model out (``MJWarpSolverCfg.save_to_mjcf``) so it can be compared
term by term with the plain-MuJoCo sim2sim model (:mod:`sim2sim.compare_models`).

The model is written when the solver is created, before any startup event runs, so it holds the
nominal (not domain-randomized) parameters. Startup events that change the model (the torso lock of
the TorsoFixed task) are applied by the comparison script itself.

.. code-block:: bash

    HEADLESS=1 uv run python -m sim2sim.dump_isaac_mjcf --task RobinionGym-Velocity-Robinion-TorsoFixed \
        --out logs/sim2sim/isaac_model.xml
"""

from __future__ import annotations

import argparse
import os

import gymnasium as gym

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import robinion_gym.tasks  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=str, default="RobinionGym-Velocity-Robinion-TorsoFixed")
    parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
    parser.add_argument("--out", default="logs/sim2sim/isaac_model.xml")
    add_launcher_args(parser)
    args, hydra_args = setup_preset_cli(parser)

    env_cfg, _ = resolve_task_config(args.task, args.agent, play_mode=True, overrides=hydra_args)
    env_cfg.scene.num_envs = 1
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # ``sim.physics`` is either the resolved NewtonCfg or the preset holder around it.
    physics = env_cfg.sim.physics
    presets = [physics] if hasattr(physics, "solver_cfg") else [p for p in vars(physics).values() if hasattr(p, "solver_cfg")]
    for preset in presets:
        preset.solver_cfg.save_to_mjcf = out
    print(f"[INFO] save_to_mjcf set on {len(presets)} physics config(s) ({type(physics).__name__})", flush=True)

    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        env.reset()
        print(f"[INFO] wrote {out}" if os.path.isfile(out) else f"[ERROR] {out} was not written", flush=True)
        env.close()


if __name__ == "__main__":
    main()
