"""SIMPAT stage-4 policies (no Isaac Lab imports, so plain-MuJoCo scripts can use it)."""

from __future__ import annotations

import glob
import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DIR = os.path.join(REPO_DIR, "logs", "rsl_rl", "robinion_velocity")
#: Policy label -> run directory glob. A-s42 is the v0.7 run.
POLICIES = {"A-s42": "*_v0.7-torso-fixed"} | {
    f"{c}-s{s}": f"*_simpat-{c}-s{s}" for c in "ABCDE" for s in (42, 43, 44) if (c, s) != ("A", 42)
}


def checkpoint(pattern: str) -> str:
    runs = sorted(glob.glob(os.path.join(RUN_DIR, pattern)))
    if len(runs) != 1:
        raise FileNotFoundError(f"{pattern}: expected one run, found {runs}")
    return os.path.join(runs[0], "model_11999.pt")
