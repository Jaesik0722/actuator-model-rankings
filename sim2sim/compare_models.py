"""Compare the training model (Isaac Lab -> Newton -> MuJoCo) with the plain-MuJoCo sim2sim model.

Both are loaded as ``mujoco.MjModel``: the training one from the MJCF written by
:mod:`sim2sim.dump_isaac_mjcf`, the sim2sim one from :func:`sim2sim.robinion_mujoco.build_model`.
Bodies and joints are matched by their URDF names (the Isaac names carry the USD prim path as a
prefix). Every row reports both values and flags the ones that differ beyond a tolerance.

.. code-block:: bash

    .venv/bin/python -m sim2sim.compare_models --isaac logs/sim2sim/isaac_model.xml \
        --out logs/sim2sim/model_compare.md
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import mujoco
import numpy as np

from . import robinion_mujoco as rm

#: Relative tolerance for "same value" (mass, inertia, damping, ...) and absolute one for lengths [m].
REL_TOL = 1e-3
POS_TOL = 1e-4


def short(name: str) -> str:
    """URDF name of a body/joint: the part after the last ``_Robot_Physics_`` or the trailing link name."""
    m = re.search(r"_Robot_Physics_(.+)$", name)
    if m:
        return m.group(1)
    m = re.search(r"([a-z]+(?:_[a-z]+)*_(?:link|joint))$", name)
    if not m:
        return name
    # Body names are the joined prim path; keep only the last "<side>_<part>_link".
    parts = m.group(1)
    for side in ("left_", "right_"):
        idx = parts.rfind(side)
        if idx >= 0:
            return parts[idx:]
    return parts.split("_link_")[-1] if "_link_" in parts else parts


def body_map(model: mujoco.MjModel) -> dict[str, int]:
    out = {}
    for b in range(1, model.nbody):
        out[short(model.body(b).name)] = b
    return out


def joint_map(model: mujoco.MjModel) -> dict[str, int]:
    return {short(model.joint(j).name): j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}


def body_inertia_world_axes(model: mujoco.MjModel, b: int) -> np.ndarray:
    """Full 3x3 inertia about the COM, in the body frame (undoes MuJoCo's principal-axis rotation)."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.body_iquat[b])
    rot = rot.reshape(3, 3)
    return rot @ np.diag(model.body_inertia[b]) @ rot.T


def rel_diff(a: float, b: float) -> float:
    scale = max(abs(a), abs(b), 1e-12)
    return abs(a - b) / scale


class Report:
    def __init__(self):
        self.lines: list[str] = []
        self.flags = 0

    def h(self, text: str) -> None:
        self.lines += ["", f"## {text}", ""]

    def table(self, header: list[str], rows: list[list[str]]) -> None:
        self.lines.append("| " + " | ".join(header) + " |")
        self.lines.append("|" + "---|" * len(header))
        for r in rows:
            self.lines.append("| " + " | ".join(r) + " |")

    def text(self, t: str) -> None:
        self.lines.append(t)


def fmt(x: float) -> str:
    return f"{x:.6g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isaac", default="logs/sim2sim/isaac_model.xml")
    parser.add_argument("--out", default="logs/sim2sim/model_compare.md")
    parser.add_argument("--torso-fixed", action="store_true", default=True,
                        help="The training task locks torso pitch (v0.7); skip its range in the comparison.")
    args = parser.parse_args()

    isaac = mujoco.MjModel.from_xml_path(args.isaac)
    s2s, _ = rm.build_model()
    rep = Report()
    rep.text("# Isaac Lab (training) vs MuJoCo (sim2sim) model comparison")
    rep.text("")
    rep.text("`!` marks a value that differs beyond tolerance "
             f"(relative {REL_TOL:g}, positions {POS_TOL * 1000:g} mm).")

    # --- global ---------------------------------------------------------------------------------
    rep.h("Global")
    ib, sb = body_map(isaac), body_map(s2s)
    ij, sj = joint_map(isaac), joint_map(s2s)
    rows = [
        ["bodies (excl. world)", str(isaac.nbody - 1), str(s2s.nbody - 1)],
        ["hinge joints", str(len(ij)), str(len(sj))],
        ["dofs", str(isaac.nv), str(s2s.nv)],
        ["equalities (loop closures)", str(isaac.neq), str(s2s.neq)],
        ["total mass [kg]", fmt(isaac.body_mass.sum()), fmt(s2s.body_mass.sum())],
        ["integrator", str(mujoco.mjtIntegrator(isaac.opt.integrator).name), str(mujoco.mjtIntegrator(s2s.opt.integrator).name)],
        ["cone", str(mujoco.mjtCone(isaac.opt.cone).name), str(mujoco.mjtCone(s2s.opt.cone).name)],
        ["impratio", fmt(isaac.opt.impratio), fmt(s2s.opt.impratio)],
        ["timestep in MJCF [s]", fmt(isaac.opt.timestep), fmt(s2s.opt.timestep)],
        ["solver iterations", str(isaac.opt.iterations), str(s2s.opt.iterations)],
    ]
    rep.table(["item", "Isaac Lab", "sim2sim"], rows)
    rep.text("")
    rep.text("Isaac Lab passes its own step (`sim.dt` = 1/400 s) and solver settings to MJWarp at run time, "
             "so the MJCF `timestep` and `iterations` are not what the training used.")

    only_i = sorted(set(ib) - set(sb))
    only_s = sorted(set(sb) - set(ib))
    if only_i or only_s:
        rep.text("")
        rep.text(f"Bodies only in Isaac Lab: {only_i or '-'}; only in sim2sim: {only_s or '-'}")

    # --- bodies ---------------------------------------------------------------------------------
    rep.h("Bodies: mass, COM, inertia")
    rows = []
    for name in sorted(set(ib) & set(sb)):
        a, b = ib[name], sb[name]
        ma, mb = isaac.body_mass[a], s2s.body_mass[b]
        ca, cb = isaac.body_ipos[a], s2s.body_ipos[b]
        Ia, Ib = body_inertia_world_axes(isaac, a), body_inertia_world_axes(s2s, b)
        dm = rel_diff(ma, mb)
        dc = float(np.linalg.norm(ca - cb))
        dI = float(np.linalg.norm(Ia - Ib) / max(np.linalg.norm(Ia), np.linalg.norm(Ib), 1e-12))
        flag = "!" if (dm > REL_TOL or dc > POS_TOL or dI > 1e-2) else ""
        if flag:
            rep.flags += 1
        rows.append([name, fmt(ma), fmt(mb), f"{dm * 100:.2f}", f"{dc * 1000:.2f}", f"{dI * 100:.2f}", flag])
    rep.table(["body", "mass Isaac [kg]", "mass sim2sim [kg]", "Δmass [%]", "ΔCOM [mm]", "Δinertia [%]", ""], rows)
    rep.text("")
    rep.text("Δinertia is the Frobenius norm of the difference of the full inertia tensors about the COM "
             "(body frame), relative to the larger one. MuJoCo's `balanceinertia` in the sim2sim import "
             "may adjust inertias that violate the triangle inequality.")

    # --- kinematics: body placement in the default pose -----------------------------------------
    rep.h("Kinematics: body positions in the default pose")
    di, ds = mujoco.MjData(isaac), mujoco.MjData(s2s)
    for model, data, jm in ((isaac, di, ij), (s2s, ds, sj)):
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = [0.0, 0.0, rm.INIT_BASE_HEIGHT]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        for name, j in jm.items():
            data.qpos[model.jnt_qposadr[j]] = rm.default_joint_pos(name)
        mujoco.mj_forward(model, data)
    rows = []
    worst = 0.0
    for name in sorted(set(ib) & set(sb)):
        pa, pb = di.xpos[ib[name]], ds.xpos[sb[name]]
        d = float(np.linalg.norm(pa - pb))
        worst = max(worst, d)
        if d > POS_TOL:
            rep.flags += 1
            rows.append([name, " ".join(f"{v:+.4f}" for v in pa), " ".join(f"{v:+.4f}" for v in pb), f"{d * 1000:.2f}"])
    rep.text(f"Largest body-origin offset over all bodies: {worst * 1000:.3f} mm.")
    if rows:
        rep.text("")
        rep.table(["body", "Isaac xpos [m]", "sim2sim xpos [m]", "Δ [mm]"], rows)

    # --- joints ---------------------------------------------------------------------------------
    rep.h("Joints: limits and passive dynamics")
    rows = []
    for name in sorted(set(ij) & set(sj)):
        a, b = ij[name], sj[name]
        ra, rb = isaac.jnt_range[a], s2s.jnt_range[b]
        da, db = isaac.dof_damping[isaac.jnt_dofadr[a]], s2s.dof_damping[s2s.jnt_dofadr[b]]
        fa, fb = isaac.dof_frictionloss[isaac.jnt_dofadr[a]], s2s.dof_frictionloss[s2s.jnt_dofadr[b]]
        aa, ab = isaac.dof_armature[isaac.jnt_dofadr[a]], s2s.dof_armature[s2s.jnt_dofadr[b]]
        axa, axb = isaac.jnt_axis[a], s2s.jnt_axis[b]
        diffs = []
        if np.abs(ra - rb).max() > 1e-4 and not (args.torso_fixed and name == "torso_pitch_joint"):
            diffs.append("range")
        if rel_diff(da, db) > REL_TOL:
            diffs.append("damping")
        if rel_diff(fa, fb) > REL_TOL:
            diffs.append("frictionloss")
        if rel_diff(aa, ab) > REL_TOL:
            diffs.append("armature")
        if np.abs(axa - axb).max() > 1e-6:
            diffs.append("axis")
        if diffs:
            rep.flags += 1
        rows.append([
            name, f"{ra[0]:+.3f}..{ra[1]:+.3f}", f"{rb[0]:+.3f}..{rb[1]:+.3f}", fmt(da), fmt(db), fmt(fa), fmt(fb),
            fmt(aa), fmt(ab), ", ".join(diffs),
        ])
    rep.table(["joint", "range Isaac", "range sim2sim", "damping I", "damping S", "frictionloss I",
               "frictionloss S", "armature I", "armature S", "differs"], rows)

    # --- actuators --------------------------------------------------------------------------------
    rep.h("Actuation")
    rows = []
    for name in sorted(set(ij) & set(sj)):
        a, b = ij[name], sj[name]
        fa = isaac.jnt_actfrcrange[a] if isaac.jnt_actfrclimited[a] else None
        acts = [i for i in range(s2s.nu) if s2s.actuator_trnid[i, 0] == b]
        fb = s2s.actuator_forcerange[acts[0]] if acts else None
        ia = [i for i in range(isaac.nu) if isaac.actuator_trnid[i, 0] == a]
        rows.append([name, "-" if fa is None else f"±{fa[1]:.3g}", "-" if fb is None else f"±{fb[1]:.3g}",
                     str(len(ia)), str(len(acts))])
    rep.table(["joint", "force limit Isaac [N·m]", "force limit sim2sim [N·m]", "MJCF actuators Isaac",
               "MJCF actuators sim2sim"], rows)
    rep.text("")
    rep.text("In training the BAM torque is computed by Isaac Lab's Newton actuator path and written as joint "
             "force, so the Isaac MJCF need not carry its own actuators.")

    # --- loop closures ----------------------------------------------------------------------------
    rep.h("Loop closures (connect equalities)")
    rows = []
    for model, label in ((isaac, "Isaac"), (s2s, "sim2sim")):
        for e in range(model.neq):
            b1, b2 = model.eq_obj1id[e], model.eq_obj2id[e]
            rows.append([label, short(model.body(b1).name), short(model.body(b2).name),
                         " ".join(f"{v:+.4f}" for v in model.eq_data[e, 0:3]),
                         " ".join(f"{v:.3g}" for v in model.eq_solref[e]),
                         " ".join(f"{v:.3g}" for v in model.eq_solimp[e, :3])])
    rep.table(["model", "body 1", "body 2", "anchor", "solref", "solimp"], rows)

    # --- contacts ---------------------------------------------------------------------------------
    rep.h("Contact geometry and parameters")
    rows = []
    for model, label in ((isaac, "Isaac"), (s2s, "sim2sim")):
        kinds: dict[str, int] = {}
        fr = set()
        sr = set()
        for g in range(model.ngeom):
            if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
                continue
            if model.geom_bodyid[g] == 0:
                rows.append([label, "ground", mujoco.mjtGeom(model.geom_type[g]).name, fmt(model.geom_friction[g, 0]),
                             " ".join(f"{v:.3g}" for v in model.geom_solref[g]), "-"])
                continue
            t = mujoco.mjtGeom(model.geom_type[g]).name
            kinds[t] = kinds.get(t, 0) + 1
            fr.add(round(float(model.geom_friction[g, 0]), 4))
            sr.add(tuple(round(float(v), 4) for v in model.geom_solref[g]))
        rows.append([label, "robot", ", ".join(f"{k}×{v}" for k, v in sorted(kinds.items())),
                     ", ".join(map(str, sorted(fr))), "; ".join(" ".join(map(str, s)) for s in sorted(sr)), ""])
    rep.table(["model", "geoms", "types", "sliding friction", "solref", ""], rows)
    rep.text("")
    rep.text("MuJoCo combines two geoms' friction with the maximum, so the robot geom friction is the "
             "effective foot-ground friction whenever it is above the ground's 0.3. In training the "
             "`foot_contact` event resamples the foot friction in 0.3-1.2 and the contact solref "
             "time constant in 0.01-0.04 s at every reset; the MJCF holds the values before that event.")

    # Foot contact shapes in detail.
    rows = []
    for model, label, bm in ((isaac, "Isaac", ib), (s2s, "sim2sim", sb)):
        for link in rm.FOOT_LINKS:
            b = bm[link]
            for g in range(model.ngeom):
                if model.geom_bodyid[g] != b or (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0):
                    continue
                rows.append([label, link, mujoco.mjtGeom(model.geom_type[g]).name,
                             " ".join(f"{v:.4f}" for v in model.geom_size[g]),
                             " ".join(f"{v:+.4f}" for v in model.geom_pos[g]), fmt(model.geom_friction[g, 0])])
    rep.text("")
    rep.table(["model", "foot", "type", "size [m]", "pos [m]", "friction"], rows)

    rep.text("")
    rep.text(f"**Flagged rows: {rep.flags}**")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rep.lines) + "\n")
    print("\n".join(rep.lines))
    print(f"\n[INFO] wrote {out}")


if __name__ == "__main__":
    main()
