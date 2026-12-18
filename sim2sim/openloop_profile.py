"""Open-loop joint command profile shared by the Isaac Lab and MuJoCo fixed-base runs.

The robot hangs with its base welded in the air (feet clear of the ground, gravity on) and every
servo tracks the same scripted position targets. Steps show the servo's transient (delay, rise,
overshoot), sines show tracking under changing gravity load, and the combined segment moves the
legs the way walking does. Nothing here imports a simulator.
"""

from __future__ import annotations

import math

from .robinion_mujoco import default_joint_pos

PHYSICS_DT = 1.0 / 400.0
DURATION = 12.0
BASE_HEIGHT = 1.0
#: Servo command delay [physics steps], fixed in both engines (training samples 1-3).
DELAY_STEPS = 2
VIN = 14.8

SERVO_JOINTS = [
    "left_hip_yaw_joint", "left_hip_roll_joint", "left_front_thigh_pitch_joint", "left_knee_pitch_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_yaw_joint", "right_hip_roll_joint", "right_front_thigh_pitch_joint", "right_knee_pitch_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "torso_pitch_joint", "head_yaw_joint", "head_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_yaw_joint", "left_elbow_pitch_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_yaw_joint", "right_elbow_pitch_joint",
]
#: Joints reported in the comparison: the policy joints of v0.7 plus the coupled knees.
REPORT_JOINTS = [
    "left_hip_yaw_joint", "left_hip_roll_joint", "left_front_thigh_pitch_joint", "left_knee_pitch_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_yaw_joint", "right_hip_roll_joint", "right_front_thigh_pitch_joint", "right_knee_pitch_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "left_front_shin_pitch_joint", "right_front_shin_pitch_joint",
]

#: (start [s], end [s], label) of the profile segments, for the report.
SEGMENTS = [
    (0.0, 1.0, "hold default"),
    (1.0, 3.0, "hip roll / yaw sines"),
    (3.0, 5.0, "hip pitch steps"),
    (5.0, 7.0, "ankle sines"),
    (7.0, 10.0, "walking-like leg motion"),
    (10.0, 12.0, "return to default"),
]


def _sin(t: float, amp: float, hz: float, phase: float = 0.0) -> float:
    return amp * math.sin(2.0 * math.pi * hz * t + phase)


def targets(t: float) -> dict[str, float]:
    """Servo position targets [rad] at time ``t`` [s] (knee follows ``-front_thigh_pitch``)."""
    q = {name: default_joint_pos(name) for name in SERVO_JOINTS}
    if 1.0 <= t < 3.0:
        q["left_hip_roll_joint"] += _sin(t - 1.0, 0.3, 1.0)
        q["right_hip_roll_joint"] += _sin(t - 1.0, -0.3, 1.0)
        q["left_hip_yaw_joint"] += _sin(t - 1.0, 0.3, 1.5)
        q["right_hip_yaw_joint"] += _sin(t - 1.0, 0.3, 1.5)
    elif 3.0 <= t < 5.0:
        step = -0.5 if t < 4.0 else 0.0
        q["left_front_thigh_pitch_joint"] += step
        q["right_front_thigh_pitch_joint"] += -0.5 - step
    elif 5.0 <= t < 7.0:
        for side, ph in (("left", 0.0), ("right", math.pi)):
            q[f"{side}_ankle_pitch_joint"] += _sin(t - 5.0, 0.4, 1.5, ph)
            q[f"{side}_ankle_roll_joint"] += _sin(t - 5.0, 0.2, 2.0, ph)
    elif 7.0 <= t < 10.0:
        for side, ph in (("left", 0.0), ("right", math.pi)):
            s = math.sin(2.0 * math.pi * 2.5 * (t - 7.0) + ph)
            q[f"{side}_front_thigh_pitch_joint"] += -0.25 * s  # swing forward/back
            q[f"{side}_ankle_pitch_joint"] += -0.3 * max(s, 0.0)  # knee bend while the leg swings forward
            q[f"{side}_hip_roll_joint"] += 0.08 * math.sin(2.0 * math.pi * 1.25 * (t - 7.0))
    if 1.0 <= t < 10.0:
        q["left_shoulder_pitch_joint"] += _sin(t - 1.0, 0.5, 0.5)
        q["right_shoulder_pitch_joint"] += _sin(t - 1.0, -0.5, 0.5)
    for side in ("left", "right"):
        q[f"{side}_knee_pitch_joint"] = -q[f"{side}_front_thigh_pitch_joint"]
    return q


def num_steps() -> int:
    return int(round(DURATION / PHYSICS_DT))
