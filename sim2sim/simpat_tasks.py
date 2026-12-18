"""SIMPAT stage 4: the four actuator-model training conditions, registered as extra Gym tasks.

Kept outside ``robinion_gym`` (paper-specific; distributed in actuator-model-rankings). The training CLI loads them through
its external-callback hook::

    HEADLESS=1 uv run isaaclab train --rl_library rsl_rl --external_callback sim2sim.simpat_tasks.register \
        --task SIMPAT-C-TunedPD --num_envs 4096 --max_iterations 12000 --seed 43 --run_name simpat-C-s43

All four start from the v0.7 task (``RobinionTorsoFixedEnvCfg``: 14 policy joints, torso locked) and
keep its rewards, commands, observation noise and push curriculum. Only the actuator model and the
physical domain randomization change:

=====  ======================  ================================================================
A      BAM + randomization     v0.7 unchanged (BAM m5, contact/mass/inertia/actuator randomization)
B      BAM, no randomization   BAM m5 at nominal (14.8 V, 1-step delay); no contact, mass, inertia
                               or actuator randomization
C      tuned PD + rand.        Isaac Lab DCMotor per servo type with the stage-3 PD fit (Kp, Kd,
                               armature, Coulomb friction, torque-speed limit); same contact/mass/
                               inertia randomization as A, actuator randomization mapped to PD
                               (stiffness/damping x0.8-1.2, joint friction x0.85-1.15)
D      default PD + rand.      as C with the hand-picked pre-BAM gains (commit ``9ee3bfc^``)
=====  ======================  ================================================================
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym

import isaaclab.envs.mdp as base_mdp
from isaaclab.actuators import DCMotorCfg, DelayedPDActuatorCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from robinion_gym.robots import robinion as rb
from robinion_gym.tasks.velocity.velocity_env_cfg import RobinionTorsoFixedEnvCfg

REPO_DIR = Path(__file__).resolve().parents[1]
#: Stage-3 PD fit without command delay (DCMotor has none), per servo type.
PD_FITS = REPO_DIR / "logs" / "simpat" / "stage3_nodelay_fits.json"

#: Servo type -> (joint-name patterns, torque limit [N.m], no-load speed [rad/s]).
SERVO_GROUPS = {
    "xh540": (rb._LEG_XH540_JOINTS, 11.7, 4.817),
    "xm540": (rb._XM540_JOINTS, 12.9, 3.875),
    "xm430": (rb._XM430_JOINTS, 4.8, 5.969),
}

#: Hand-picked DCMotor gains before BAM (``src/robinion_gym/robots/robinion.py`` at ``9ee3bfc^``).
DEFAULT_PD = {
    "stiffness": {
        ".*_hip_yaw_joint": 60.0, ".*_hip_roll_joint": 90.0, ".*_front_thigh_pitch_joint": 100.0,
        ".*_knee_pitch_joint": 120.0, ".*_ankle_pitch_joint": 60.0, ".*_ankle_roll_joint": 50.0,
        "torso_pitch_joint": 80.0, ".*_shoulder_pitch_joint": 50.0, ".*_shoulder_roll_joint": 50.0,
        ".*_elbow_yaw_joint": 25.0, ".*_elbow_pitch_joint": 40.0, "head_yaw_joint": 15.0, "head_pitch_joint": 15.0,
    },
    "damping": {
        ".*_hip_yaw_joint": 1.5, ".*_hip_roll_joint": 2.2, ".*_front_thigh_pitch_joint": 2.5,
        ".*_knee_pitch_joint": 3.0, ".*_ankle_pitch_joint": 1.5, ".*_ankle_roll_joint": 1.2,
        "torso_pitch_joint": 2.0, ".*_shoulder_pitch_joint": 1.2, ".*_shoulder_roll_joint": 1.2,
        ".*_elbow_yaw_joint": 0.6, ".*_elbow_pitch_joint": 1.0, "head_yaw_joint": 0.4, "head_pitch_joint": 0.4,
    },
    "armature": 0.038,
    "friction": 0.0,
}


@configclass
class DelayedDCMotorCfg(DCMotorCfg, DelayedPDActuatorCfg):
    """DCMotor with a fixed command delay (evaluation only): authored as Newton PD + DC clamping + delay."""

    class_type: type | str = "isaaclab.actuators.actuator_pd:DelayedPDActuator"


def _subset(table: dict[str, float], patterns: list[str]) -> dict[str, float]:
    return {k: v for k, v in table.items() if k in patterns}


def _dcmotor_actuators(params: dict[str, dict]) -> dict:
    """DCMotor groups replacing the three BAM groups; ``params[servo]`` gives stiffness, damping, armature, friction."""
    acts = {}
    for name, (joints, effort, vmax) in SERVO_GROUPS.items():
        p = params[name]
        acts[name if name != "xh540" else "legs"] = DCMotorCfg(
            joint_names_expr=joints,
            stiffness=p["stiffness"],
            damping=p["damping"],
            armature=p["armature"],
            friction=p["friction"],
            saturation_effort=effort,
            actuator_effort_limit=effort,
            joint_effort_limit=effort,
            actuator_velocity_limit=vmax,
        )
    return acts


def _tuned_pd_params() -> dict[str, dict]:
    fits = {f["servo"]: f["pd_tuned"] for f in json.loads(PD_FITS.read_text())}
    out = {}
    for name in SERVO_GROUPS:
        f = fits[name]
        if f["delay"] != 0.0:
            raise ValueError(f"{PD_FITS} was fitted with a command delay; refit with --pd-no-delay")
        out[name] = dict(stiffness=f["kp"], damping=f["kd"], armature=f["armature"], friction=f["coulomb"])
    return out


def _default_pd_params() -> dict[str, dict]:
    out = {}
    for name, (joints, _, _) in SERVO_GROUPS.items():
        out[name] = dict(
            stiffness=_subset(DEFAULT_PD["stiffness"], joints), damping=_subset(DEFAULT_PD["damping"], joints),
            armature=DEFAULT_PD["armature"], friction=DEFAULT_PD["friction"],
        )
    return out


def _pd_actuator_randomization() -> EventTerm:
    """PD counterpart of ``randomize_bam_actuator`` (kp x0.8-1.2 -> stiffness and damping x0.8-1.2)."""
    return EventTerm(
        func=base_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[j for g in SERVO_GROUPS.values() for j in g[0]]),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )


def _pd_friction_randomization() -> EventTerm:
    """PD counterpart of the BAM gearbox-friction scale (x0.85-1.15) on the servo joints."""
    return EventTerm(
        func=base_mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[j for g in SERVO_GROUPS.values() for j in g[0]]),
            "friction_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "uniform",
        },
    )


@configclass
class SimpatAEnvCfg(RobinionTorsoFixedEnvCfg):
    """A: BAM + randomization (= v0.7)."""


@configclass
class SimpatBEnvCfg(RobinionTorsoFixedEnvCfg):
    """B: BAM without physical domain randomization."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.events.foot_contact = None
        self.events.randomize_mass = None
        self.events.randomize_inertia = None
        self.events.randomize_actuator = None
        for act in self.scene.robot.actuators.values():
            if hasattr(act, "min_delay"):
                act.vin = 14.8
                act.vin_range = None
                # Identified command delay 2.5-3.1 ms = about one 400 Hz step.
                act.min_delay = 1
                act.max_delay = 1


@configclass
class SimpatCEnvCfg(RobinionTorsoFixedEnvCfg):
    """C: stage-3 tuned PD (DCMotor) + randomization."""

    def __post_init__(self) -> None:
        super().__post_init__()
        passive = self.scene.robot.actuators["passive_bars"]
        self.scene.robot.actuators = {**_dcmotor_actuators(_tuned_pd_params()), "passive_bars": passive}
        self.events.randomize_actuator = _pd_actuator_randomization()
        self.events.randomize_pd_friction = _pd_friction_randomization()


@configclass
class SimpatDEnvCfg(RobinionTorsoFixedEnvCfg):
    """D: pre-BAM hand-picked PD (DCMotor) + randomization."""

    def __post_init__(self) -> None:
        super().__post_init__()
        passive = self.scene.robot.actuators["passive_bars"]
        self.scene.robot.actuators = {**_dcmotor_actuators(_default_pd_params()), "passive_bars": passive}
        self.events.randomize_actuator = _pd_actuator_randomization()


@configclass
class SimpatEEnvCfg(SimpatCEnvCfg):
    """E: stage-3 tuned PD (DCMotor) without physical domain randomization (PD counterpart of B)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.events.foot_contact = None
        self.events.randomize_mass = None
        self.events.randomize_inertia = None
        self.events.randomize_actuator = None
        self.events.randomize_pd_friction = None


TASKS = {
    "SIMPAT-A-BamRand": "SimpatAEnvCfg",
    "SIMPAT-B-BamNoRand": "SimpatBEnvCfg",
    "SIMPAT-C-TunedPD": "SimpatCEnvCfg",
    "SIMPAT-D-DefaultPD": "SimpatDEnvCfg",
    "SIMPAT-E-TunedPDNoRand": "SimpatEEnvCfg",
}


def register() -> list[str]:
    """External callback for ``isaaclab train``: register the tasks and hand back the CLI arguments."""
    from robinion_gym.tasks.velocity.config.robinion import agents

    for task_id, cls in TASKS.items():
        if task_id in gym.registry:
            continue
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}:{cls}",
                "default_agent": "rsl_rl",
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
            },
        )
    return sys.argv[1:]
