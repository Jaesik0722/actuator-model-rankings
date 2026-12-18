"""SIMPAT terrain test: traverse success, fall and stuck rates of the stage-4 policies on uneven ground.

All policies were trained on flat ground only, so this is an out-of-distribution test. The world is
the B condition (BAM nominal) on a height field with larger contact buffers and a terrain-relative
height termination. ``--contacts newton`` (default, the paper protocol) uses the collision pipeline of
``RobinionRoughEnvCfg``; ``mujoco`` keeps the training contact model, whose box-on-mesh contacts
are unstable (falls even on the flat tile).

Terrain: one row of 8 m tiles (5 cm cells, 1 mm height steps so slopes are not 5 mm stairs), one terrain type per column at a fixed level:
flat, random bumps 0.5/1/2/3 cm, slope up and down 2.5/5/10 deg. Robots start on the tile's
centre platform with a random heading and walk forward for ``--walk-s`` at ``--vx``; on a pyramid
tile walking outward is downhill, on an inverted pyramid it is uphill.

Outcome per robot, from the planar distance d covered vs. the commanded distance D = vx * walk_s:
fall (termination), stuck (d < 0.3 D), partial (0.3 D <= d < 0.7 D), success (d >= 0.7 D).

    HEADLESS=1 PYTHONPATH=$PWD uv run python sim2sim/simpat_terrain.py --feet box --out logs/simpat/terrain/terrain.csv
"""

from __future__ import annotations

import argparse
import csv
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
from sim2sim.simpat_policies import POLICIES, checkpoint

TASK = "SIMPAT-B-BamNoRand"
TILE = 8.0
#: Column name -> (kind, parameter): bumps = max height [m], slope = angle [deg].
TERRAINS = {
    "flat": ("slope", 0.0),
    "bumps_0.5cm": ("bumps", 0.005),
    "bumps_1cm": ("bumps", 0.01),
    "bumps_2cm": ("bumps", 0.02),
    "bumps_3cm": ("bumps", 0.03),
    "up_2.5deg": ("up", 2.5),
    "up_5deg": ("up", 5.0),
    "up_10deg": ("up", 10.0),
    "down_2.5deg": ("slope", 2.5),
    "down_5deg": ("slope", 5.0),
    "down_10deg": ("slope", 10.0),
}


def _terrain_cfg():
    from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
    from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
    from isaaclab.terrains import height_field as hf

    share = 1.0 / len(TERRAINS)
    subs = {}
    for name, (kind, p) in TERRAINS.items():
        if kind == "bumps":
            subs[name] = hf.HfRandomUniformTerrainCfg(proportion=share, noise_range=(0.0, p), noise_step=0.005,
                                                      downsampled_scale=0.15)
        else:
            s = math.tan(math.radians(p))
            cls = hf.HfInvertedPyramidSlopedTerrainCfg if kind == "up" else hf.HfPyramidSlopedTerrainCfg
            subs[name] = cls(proportion=share, slope_range=(s, s), platform_width=1.0)
    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=(TILE, TILE), border_width=10.0, num_rows=1, num_cols=len(TERRAINS),
            horizontal_scale=0.05, vertical_scale=0.001, slope_threshold=None, use_cache=False,
            curriculum=True, difficulty_range=(1.0, 1.0), sub_terrains=subs, seed=1,
        ),
        max_init_terrain_level=0,
        collision_group=-1,
        # Ground friction as high as the nominal foot (1.0): MuJoCo contacts take the larger of the two
        # (so the 0.3 plane of training gives 1.0), but other combine rules would make the ground slippery.
        physics_material=RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
        debug_vis=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Terrain test of the SIMPAT policies.")
    parser.add_argument("--feet", choices=["box", "mesh"], required=True,
                        help="box = training sole box; mesh = the foot mesh (convex hull) of the real foot.")
    parser.add_argument("--contacts", choices=["mujoco", "mujoco-multiccd", "newton"], default="newton")
    parser.add_argument("--vx", type=float, default=0.3)
    parser.add_argument("--settle-s", type=float, default=1.0)
    parser.add_argument("--walk-s", type=float, default=12.0)
    parser.add_argument("--robots-per-cell", type=int, default=40, help="Robots per (policy, terrain).")
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    parser.add_argument("--diag", action="store_true",
                        help="Print per-terrain forward speed and foot contact force ratio every second.")
    parser.add_argument("--out", required=True)
    add_launcher_args(parser)
    simpat_tasks.register()
    args, hydra_args = setup_preset_cli(parser)

    from isaaclab.managers import SceneEntityCfg
    from isaaclab.managers import TerminationTermCfg as DoneTerm
    from isaaclab.sensors import RayCasterCfg, patterns
    from isaaclab_newton.physics import NewtonCollisionPipelineCfg

    from robinion_gym.robots.robinion import HUMANOID_ASSETS_DIR
    from robinion_gym.tasks.velocity import mdp

    labels = args.policies
    n_pol, n_ter = len(labels), len(TERRAINS)
    n = n_pol * n_ter * args.robots_per_cell
    env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=False, overrides=hydra_args)
    env_cfg.scene.num_envs = n
    env_cfg.scene.env_spacing = 0.0
    env_cfg.episode_length_s = 1.0e4
    env_cfg.rewards = None
    env_cfg.curriculum = None
    env_cfg.events.push_robot.params["velocity_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
    env_cfg.events.reset_all.params["pose_range"]["x"] = (-0.1, 0.1)
    env_cfg.events.reset_all.params["pose_range"]["y"] = (-0.1, 0.1)
    for term_cfg in vars(env_cfg.commands).values():
        if hasattr(term_cfg, "debug_vis"):
            term_cfg.debug_vis = False
    env_cfg.scene.ground = _terrain_cfg()
    if args.feet == "mesh":
        env_cfg.scene.robot.spawn.usd_path = os.path.join(HUMANOID_ASSETS_DIR, "robonionv2_meshfeet.usda")
    # Contacts: "mujoco" = the training and robinion-terrain demo setting; "newton" = the collision
    # pipeline of RobinionRoughEnvCfg. Both get the larger contact buffers uneven ground needs.
    physics = env_cfg.sim.physics  # the preset is already resolved: edit the concrete config in place
    physics.solver_cfg.nconmax = 128
    physics.solver_cfg.njmax = 512
    if args.contacts == "mujoco-multiccd":
        # Several contact points per box-mesh pair instead of one (MuJoCo's multi-point convex collision).
        physics.solver_cfg.enable_multiccd = True
    if args.contacts == "newton":
        physics.solver_cfg.use_mujoco_contacts = False
        physics.collision_cfg = NewtonCollisionPipelineCfg()
    env_cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/lower_body_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)), ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.6, 0.6]), debug_vis=False,
        mesh_prim_paths=["/World/ground"], global_world_only=True,
        update_period=env_cfg.decimation * env_cfg.sim.dt,
    )
    env_cfg.terminations.term_height = DoneTerm(
        func=mdp.root_height_above_terrain_below,
        params={"minimum_height": 0.3, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )

    with launch_simulation(env_cfg, args):
        env = gym.make(TASK, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        un = env.unwrapped
        dev = un.device
        policies = []
        for lab in labels:
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
            runner.load(os.path.abspath(checkpoint(POLICIES[lab])))
            policies.append(runner.get_inference_policy(device=str(dev)))
        robot = un.scene["robot"]
        vel_term = un.command_manager.get_term("base_velocity")
        gait_term = un.command_manager.get_term("gait_mode")
        # The importer gives each column a contiguous block of envs; interleave the policies so every
        # policy has the same number of robots on every tile.
        idx = torch.arange(n, device=dev)
        pol_id = idx % n_pol
        ter_id = un.scene.terrain.terrain_types.long()
        counts = torch.zeros(n_pol, n_ter, dtype=torch.long)
        for i in range(n_pol):
            for j in range(n_ter):
                counts[i, j] = int(((pol_id == i) & (ter_id == j)).sum())
        print(f"[TERRAIN] feet={args.feet} contacts={args.contacts} robots={n} per (policy, terrain): min {int(counts.min())} max {int(counts.max())}",
              flush=True)
        cmd = torch.zeros(n, 3, device=dev)

        def write_commands(vx: float) -> None:
            cmd[:, 0] = vx
            gait_term._command[:, 0] = 1.0
            gait_term.time_left[:] = 1.0e9
            vel_term.vel_command_b[:] = cmd
            vel_term.time_left[:] = 1.0e9
            vel_term._zero_vel_env[:] = False

        fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        tm = un.termination_manager
        term_names = [t for t in tm.active_terms if t != "term_timeout"]
        #: First termination term that ended each robot's run (-1 = none).
        cause = torch.full((n,), -1, dtype=torch.long, device=dev)

        sensor = un.scene["contact_forces"]
        foot_ids = [i for i, b in enumerate(sensor.body_names) if "foot" in b]

        def diag(t: float) -> None:
            vxb = robot.data.root_lin_vel_b.torch[:, 0]
            f = sensor.data.net_forces_w.torch[:, foot_ids]  # (n, feet, 3)
            fxy = torch.linalg.norm(f[..., :2], dim=-1).sum(-1)
            fz = f[..., 2].abs().sum(-1).clamp(min=1e-3)
            alive = ~fallen
            print(f"[DIAG] t={t:4.1f} " + " ".join(
                f"{name}: vx {float(vxb[(ter_id == j) & alive].mean()):+.2f} Fxy/Fz {float((fxy / fz)[(ter_id == j) & alive].mean()):.2f}"
                for j, name in enumerate(TERRAINS) if name in ("flat", "bumps_0.5cm", "up_2.5deg", "down_2.5deg")),
                flush=True)

        def run(steps: int, vx: float) -> None:
            nonlocal obs
            for step in range(steps):
                if args.diag and vx > 0 and step % 50 == 0:
                    diag(step * un.step_dt)
                write_commands(vx)
                actions = torch.zeros(n, un.action_manager.total_action_dim, device=dev)
                for i, pol in enumerate(policies):
                    m = pol_id == i
                    actions[m] = pol(obs[m])
                obs, _, dones, extras = env.step(actions)
                time_outs = extras.get("time_outs", torch.zeros_like(dones))
                new = dones.bool() & ~time_outs.bool() & ~fallen
                for k, name in enumerate(term_names):
                    cause[new & (cause < 0) & tm.get_term(name).bool()] = k
                fallen.__ior__(dones.bool() & ~time_outs.bool())

        with torch.inference_mode():
            env.reset()
            write_commands(0.0)
            obs = env.get_observations()
            run(round(args.settle_s / un.step_dt), 0.0)
            fallen_settle = fallen.clone()
            z_rel = robot.data.root_pos_w.torch[:, 2] - un.scene.env_origins[:, 2]
            print("[TERRAIN] base height above tile origin after settle: " + " ".join(
                f"{t}={float(z_rel[(ter_id == j) & ~fallen].mean()):.3f}" for j, t in enumerate(TERRAINS)), flush=True)
            start = robot.data.root_pos_w.torch[:, :2].clone()
            run(round(args.walk_s / un.step_dt), args.vx)
            dist = torch.linalg.norm(robot.data.root_pos_w.torch[:, :2] - start, dim=1)
            if args.diag:
                dz = robot.data.root_pos_w.torch[:, 2] - un.scene.env_origins[:, 2]
                print("[DIAG] end: " + " ".join(
                    f"{t}: dist {float(dist[(ter_id == j) & ~fallen].mean()):.2f} dz {float(dz[(ter_id == j) & ~fallen].mean()):+.3f}"
                    for j, t in enumerate(TERRAINS)), flush=True)

        target = args.vx * args.walk_s
        ok = ~fallen_settle
        success = ok & ~fallen & (dist >= 0.7 * target)
        stuck = ok & ~fallen & (dist < 0.3 * target)
        partial = ok & ~fallen & ~success & ~stuck
        rows = []
        for i, lab in enumerate(labels):
            for j, ter in enumerate(TERRAINS):
                m = (pol_id == i) & (ter_id == j) & ok
                k = max(1, int(m.sum()))
                k_n = k
                alive = m & ~fallen
                row = {
                    "feet": args.feet, "contacts": args.contacts, "terrain": ter, "policy": lab, "condition": lab[0],
                    "seed": int(lab.split("-s")[1]), "robots": int(m.sum()),
                    "settle_falls": int(((pol_id == i) & (ter_id == j) & fallen_settle).sum()),
                    "success": float((success & m).sum()) / k, "fall": float((fallen & m).sum()) / k,
                    "stuck": float((stuck & m).sum()) / k, "partial": float((partial & m).sum()) / k,
                    "mean_dist_alive": float(dist[alive].mean()) if alive.any() else float("nan"),
                }
                for t, name in enumerate(term_names):
                    row[f"end_{name.removeprefix('term_')}"] = float((m & fallen & (cause == t)).sum()) / k_n
                rows.append(row)
            print(f"[TERRAIN] {lab}: " + " ".join(
                f"{r['terrain']} S{r['success']:.0%}/F{r['fall']:.0%}/X{r['stuck']:.0%}" for r in rows[-n_ter:]),
                flush=True)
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
