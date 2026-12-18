"""Still images of the SIMPAT simulation set-ups for the paper (Isaac Sim renders, PNG).

    HEADLESS=1 PYTHONPATH=$PWD uv run python sim2sim/simpat_scenes.py --scene training --out docs/simpat/paper/figures/scenes
    HEADLESS=1 PYTHONPATH=$PWD uv run python sim2sim/simpat_scenes.py --scene terrain  --out docs/simpat/paper/figures/scenes

``training``: the parallel training scene of condition A (flat ground, many robots walking).
``terrain``: the eleven evaluation tiles of ``simpat_terrain`` with robots walking forward on each.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scene", choices=["training", "terrain", "robot"], required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--policy", default="A-s42")
parser.add_argument("--width", type=int, default=2400)
parser.add_argument("--height", type=int, default=1350)
parser.add_argument("--walk-s", type=float, default=4.0, help="Seconds simulated before the snapshots.")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.visualizer = ["kit"]
sys.argv = [sys.argv[0]]

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import robinion_gym.tasks  # noqa: E402, F401
from sim2sim import simpat_tasks  # noqa: E402
from sim2sim.simpat_policies import POLICIES, checkpoint  # noqa: E402


def main() -> None:
    simpat_tasks.register()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.scene in ("training", "robot"):
        task = next(t for t in simpat_tasks.TASKS if t.startswith("SIMPAT-A"))
    else:
        task = next(t for t in simpat_tasks.TASKS if t.startswith("SIMPAT-B"))
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=False)
    env_cfg.episode_length_s = 1.0e4
    env_cfg.rewards = None
    env_cfg.curriculum = None
    env_cfg.events.push_robot.params["velocity_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
    for term_cfg in vars(env_cfg.commands).values():
        if hasattr(term_cfg, "debug_vis"):
            term_cfg.debug_vis = False

    if args.scene == "robot":
        env_cfg.scene.num_envs = 1
        env_cfg.events.reset_all.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        n_terrain = 0
    elif args.scene == "training":
        env_cfg.scene.num_envs = 64
        env_cfg.scene.env_spacing = 1.2
        env_cfg.scene.ground.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.60, 0.56),
                                                                           roughness=0.9)
        n_terrain = 0
    else:
        from sim2sim.simpat_terrain import TERRAINS, _terrain_cfg

        per_tile = 3
        n_terrain = len(TERRAINS)
        env_cfg.scene.num_envs = n_terrain * per_tile
        env_cfg.scene.env_spacing = 0.0
        env_cfg.scene.ground = _terrain_cfg()
        env_cfg.scene.ground.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.58, 0.52),
                                                                           roughness=0.9)
        env_cfg.events.reset_all.params["pose_range"]["x"] = (0.0, 0.0)
        env_cfg.events.reset_all.params["pose_range"]["y"] = (0.0, 0.0)
        env_cfg.events.reset_all.params["pose_range"]["yaw"] = (0.0, 0.0)  # every robot faces +x
        physics = env_cfg.sim.physics
        from isaaclab_newton.physics import NewtonCollisionPipelineCfg

        physics.solver_cfg.nconmax = 128
        physics.solver_cfg.njmax = 512
        physics.solver_cfg.use_mujoco_contacts = False
        physics.collision_cfg = NewtonCollisionPipelineCfg()

    from isaaclab.visualizers.visualizer_cfg import WindowCfg
    from isaaclab_visualizers.kit.kit_visualizer_cfg import KitVisualizerCfg

    env_cfg.sim.visualizer_cfgs = KitVisualizerCfg(window=WindowCfg(size=(args.width, args.height)))

    with launch_simulation(env_cfg, args):
        env = RslRlVecEnvWrapper(gym.make(task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        u = env.unwrapped
        dev = u.device
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(os.path.abspath(checkpoint(POLICIES[args.policy])))
        policy = runner.get_inference_policy(device=str(dev))
        n = u.num_envs
        vel = u.command_manager.get_term("base_velocity")
        gait = u.command_manager.get_term("gait_mode")
        terrain = u.scene.terrain

        if args.scene == "terrain":
            # Three robots side by side on each tile, all heading +x (into the slope / over the bumps).
            idx = torch.arange(n, device=dev)
            col, k = idx // per_tile, idx % per_tile
            terrain.terrain_types[:] = col
            terrain.terrain_levels[:] = 0
            origins = terrain.terrain_origins[0, col].clone()
            origins[:, 1] += (k - 1).float() * 0.9
            terrain.env_origins[:] = origins
        cmd = torch.zeros(n, 3, device=dev)
        g = torch.Generator(device="cpu").manual_seed(3)
        if args.scene == "training":
            cmd[:, 0] = (torch.rand(n, generator=g) * 0.6 - 0.2).to(dev)
            cmd[:, 2] = (torch.rand(n, generator=g) * 0.6 - 0.3).to(dev)
        elif args.scene == "terrain":
            cmd[:, 0] = 0.3

        def write_commands() -> None:
            gait._command[:, 0] = 1.0
            gait.time_left[:] = 1.0e9
            vel.vel_command_b[:] = cmd
            vel.time_left[:] = 1.0e9
            vel._zero_vel_env[:] = False

        viz = next(v for v in u.sim.visualizers if v.cfg.backend.visualizer_type == "kit")

        def snap(name: str, eye, target) -> None:
            u.sim.set_camera_view(eye, target)
            for _ in range(8):  # let the renderer settle (accumulation, streaming)
                u.sim.render()
            rgb = np.ascontiguousarray(viz.render_rgb_array()[:, :, :3]).astype(np.uint8)
            Image.fromarray(rgb).save(out / f"{name}.png")
            print(f"[SCENES] wrote {out / name}.png", flush=True)

        with torch.inference_mode():
            obs, _ = env.reset()
            steps = round(args.walk_s / u.step_dt)
            for _ in range(steps):
                write_commands()
                obs, _, _, _ = env.step(policy(obs))

            if args.scene == "robot":
                pos = u.scene["robot"].data.root_pos_w
                pos = pos.torch if hasattr(pos, "torch") else pos
                o = pos[0].tolist()
                snap("robot_front", (o[0] + 2.0, o[1] - 1.2, 0.75), (o[0], o[1], 0.28))
                snap("robot_side", (o[0] + 0.1, o[1] - 2.3, 0.45), (o[0], o[1], 0.28))
            elif args.scene == "training":
                c = u.scene.env_origins.mean(0).tolist()
                snap("training_overview", (c[0] - 9.0, c[1] - 7.0, 5.0), (c[0], c[1], 0.2))
                # The robot on the corner facing the camera, so no other robot is in front of it.
                pos = u.scene["robot"].data.root_pos_w
                pos = pos.torch if hasattr(pos, "torch") else pos
                o = pos[int(torch.argmax(pos[:, 0] - pos[:, 1]))].tolist()
                snap("robot_closeup", (o[0] + 1.25, o[1] - 1.05, 0.62), (o[0], o[1], 0.22))
            else:
                orig = terrain.terrain_origins[0].tolist()
                xs = [p[0] for p in orig]
                ys = [p[1] for p in orig]
                cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
                span = max(ys) - min(ys)
                snap("terrain_overview", (cx - 0.9 * span, cy, 0.45 * span), (cx, cy, 0.0))
                from sim2sim.simpat_terrain import TERRAINS

                for j, name in enumerate(TERRAINS):
                    if name in ("bumps_2cm", "up_5deg", "down_5deg", "bumps_3cm"):
                        p = orig[j]
                        snap(f"tile_{name}", (p[0] - 2.2, p[1] - 2.6, p[2] + 1.4), (p[0] + 0.8, p[1], p[2] + 0.2))
        env.close()


if __name__ == "__main__":
    main()
