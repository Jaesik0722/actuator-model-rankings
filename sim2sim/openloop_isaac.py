"""Run the open-loop fixed-base profile in Isaac Lab (Newton/MJWarp + native BAM) and log joints.

The robot uses the training asset and actuator config (``ROBINION_CFG``) and the training physics
settings (400 Hz, MJWarp with the task's solver options), with three changes that make the run
deterministic and comparable with :mod:`sim2sim.openloop_mujoco`: the base is welded at
:data:`~sim2sim.openloop_profile.BASE_HEIGHT`, the servo command delay is fixed at
:data:`~sim2sim.openloop_profile.DELAY_STEPS`, and the supply voltage is fixed at the nominal value.
No domain randomization runs (no env, no events). The knee lower limit is set to 0 rad as the
training's startup event does.

.. code-block:: bash

    HEADLESS=1 uv run python -m sim2sim.openloop_isaac --out logs/sim2sim/openloop_isaac.npz
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", default="logs/sim2sim/openloop_isaac.npz")
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab_newton.sim.schemas import NewtonArticulationCfg  # noqa: E402
from isaaclab_physx.sim.schemas import PhysxArticulationCfg  # noqa: E402

from robinion_gym.robots import ROBINION_CFG  # noqa: E402
from robinion_gym.tasks.velocity.velocity_env_cfg import RobinionPhysicsCfg  # noqa: E402

from . import openloop_profile as prof  # noqa: E402


def _robot_cfg() -> ArticulationCfg:
    cfg = ROBINION_CFG.copy()
    cfg.init_state.pos = (0.0, 0.0, prof.BASE_HEIGHT)
    cfg.spawn.articulation_props = [
        PhysxArticulationCfg(enabled_self_collisions=True, solver_position_iteration_count=8,
                             solver_velocity_iteration_count=4),
        NewtonArticulationCfg(self_collision_enabled=True),
    ]
    cfg.spawn.fix_root_link = True
    for name, act in cfg.actuators.items():
        if hasattr(act, "min_delay"):
            act.min_delay = prof.DELAY_STEPS
            act.max_delay = prof.DELAY_STEPS
            act.vin = prof.VIN
            act.vin_range = None
    return cfg


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = _robot_cfg()


def main() -> None:
    sim_cfg = SimulationCfg(dt=prof.PHYSICS_DT, use_newton_actuators=True, physics=RobinionPhysicsCfg().newton_mjwarp)
    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=2.0))
        robot: Articulation = scene["robot"]
        sim.reset()

        names = list(robot.joint_names)
        idx = {n: i for i, n in enumerate(names)}
        # Knee lower limit 0 rad (training: ``knee_pitch_lower_limit`` startup event).
        limits = robot.data.joint_pos_limits.torch.clone()
        for side in ("left", "right"):
            limits[0, idx[f"{side}_knee_pitch_joint"], 0] = 0.0
        robot.write_joint_position_limit_to_sim(limits)
        # Start from the default (crouched) pose at rest, like the MuJoCo run.
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.torch.clone(),
                                       robot.data.default_joint_vel.torch.clone())
        scene.reset()
        scene.write_data_to_sim()
        sim.forward()
        scene.update(0.0)

        target = robot.data.default_joint_pos.torch.clone()
        n = prof.num_steps()
        log_q = np.zeros((n + 1, len(names)))
        log_tgt = np.zeros((n + 1, len(names)))
        log_q[0] = robot.data.joint_pos.torch[0].cpu().numpy()
        log_tgt[0] = target[0].cpu().numpy()
        for k in range(n):
            t = k * prof.PHYSICS_DT
            for name, value in prof.targets(t).items():
                target[0, idx[name]] = value
            robot.actuators.target_command.set_position_index(value=target, full_data=True)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(prof.PHYSICS_DT)
            log_q[k + 1] = robot.data.joint_pos.torch[0].cpu().numpy()
            log_tgt[k + 1] = target[0].cpu().numpy()

        out = os.path.abspath(args_cli.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, names=np.array(names), q=log_q, target=log_tgt, dt=prof.PHYSICS_DT)
        print(f"[INFO] wrote {out} ({n} steps, {len(names)} joints)", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
