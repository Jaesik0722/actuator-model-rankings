"""Figures and LaTeX tables for the SIMPAT manuscript, from the stage 3-5 result files.

    .venv/bin/python docs/simpat/paper/make_figures.py
"""

from __future__ import annotations

import csv
import glob
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
LOGS = REPO / "logs"
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

CONDS = "ABCDE"
NAMES = {"A": "A: BAM + DR", "B": "B: BAM, no DR", "C": "C: tuned PD + DR", "D": "D: default PD + DR",
         "E": "E: tuned PD, no DR"}
# Validated default categorical palette (slots 1-5, adjacent order); markers give a second, colour-free encoding.
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#ee7fac"}
MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D", "E": "v"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def rows(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))



def hu(x: float, nd: int = 0) -> str:
    """Format with round-half-up (Python's format rounds 27.5 to 28 but 0.275 * 100 to 27)."""
    from decimal import ROUND_HALF_UP, Decimal
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(round(float(x), 9))).quantize(q, rounding=ROUND_HALF_UP))


def fmtv(fmt: str, x: float) -> str:
    """``fmt`` is "{:.Nf}"; format ``x`` with N decimals, rounding half up."""
    return hu(x, int(fmt[3]))


def mean_sd(v: list[float]) -> tuple[float, float]:
    v = [x for x in v if x == x]
    if not v:
        return float("nan"), float("nan")
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def legend(ax, **kw):
    ax.legend(frameon=False, handlelength=1.6, **kw)


# ---------------------------------------------------------------- training curves
def training() -> None:
    logs = {"A-s42": LOGS / "train_v0.7.log"}
    for f in sorted(glob.glob(str(LOGS / "simpat/stage4/simpat-*.log"))):
        logs[re.search(r"simpat-(\w-s\d+)", f).group(1)] = Path(f)
    curves, final = defaultdict(list), defaultdict(list)
    for lab, f in logs.items():
        r = np.array([float(x) for x in re.findall(r"Mean reward: (-?[\d.]+)", f.read_text(errors="ignore"))])
        k = 500
        smooth = np.array([np.median(r[max(0, i - k):i + 1]) for i in range(len(r))])
        curves[lab[0]].append(smooth)
        tail = np.sort(r[-500:])
        final[lab[0]].append((np.median(tail), tail[len(tail) // 10]))
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for c in CONDS:
        n = min(len(x) for x in curves[c])
        m = np.stack([x[:n] for x in curves[c]])
        it = np.arange(n)
        ax.plot(it, np.median(m, 0), color=COLORS[c], label=NAMES[c])
        ax.fill_between(it, m.min(0), m.max(0), color=COLORS[c], alpha=0.15, lw=0)
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("Mean episode reward\n(running median, 500 it.)")
    ax.set_ylim(-400, 280)
    legend(ax, loc="lower right")
    fig.savefig(FIG / "training.pdf")
    plt.close(fig)
    with open(TAB / "training.tex", "w") as f:
        for c in CONDS:
            med = [x[0] for x in final[c]]
            p10 = [x[1] for x in final[c]]
            f.write(f"{NAMES[c]} & " + " & ".join(f"{hu(a, 0)} / {hu(b, 0)}" for a, b in final[c])
                    + f" & {hu(st.mean(med), 0)} & {hu(min(p10), 0)} \\\\\n")


# ---------------------------------------------------------------- servo validation table
def servo() -> None:
    r = [x for x in rows(LOGS / "simpat/stage3_nodelay.csv") if x["split"] == "test" and x["kp"] == "800"]
    models = [("bam", "BAM m5 (training fit)$^\\dagger$"), ("bam_m5_ho800", "BAM m5, kp 800 held out"), ("bam_m1", "BAM m1 (Coulomb--viscous)$^\\dagger$"),
              ("pd_tuned", "Tuned PD (condition C)"), ("pd_default", "Default PD (condition D)")]
    with open(TAB / "servo.tex", "w") as f:
        for key, name in models:
            cells = []
            for servo in ("xh540", "xm540", "xm430"):
                on = [float(x["mae_deg"]) for x in r if x["servo"] == servo and x["model"] == key
                      and x["trajectory"] != "lift_and_drop"]
                drop = [float(x["mae_deg"]) for x in r if x["servo"] == servo and x["model"] == key
                        and x["trajectory"] == "lift_and_drop"]
                cells += [f"{hu(st.mean(on), 2)}", f"{hu(st.mean(drop), 1)}"]
            f.write(f"{name} & " + " & ".join(cells) + " \\\\\n")


# ---------------------------------------------------------------- cross-evaluation heatmaps
def crosseval() -> None:
    g = defaultdict(list)
    for x in rows(LOGS / "simpat/crosseval/crosseval.csv"):
        g[(x["world"], float(x["push_dv"]), x["condition"])].append(x)
    for x in rows(LOGS / "simpat/crosseval/mujoco.csv"):
        g[("MuJoCo", float(x["push_dv"]), x["condition"])].append(x)
    worlds = ["A", "B", "C", "D", "E", "MuJoCo"]
    wl = ["Isaac A (BAM+DR)", "Isaac B (BAM)", "Isaac C (tuned PD+DR)", "Isaac D (default PD+DR)",
          "Isaac E (tuned PD)", "MuJoCo (BAM)"]

    def mat(dv: float, key: str, scale: float) -> np.ndarray:
        return np.array([[st.mean(float(x[key]) for x in g[(w, dv, c)]) * scale for c in CONDS] for w in worlds])

    panels = [(mat(0.5, "err_vx", 1.0), "Forward tracking error [m/s]", "{:.3f}", "Blues"),
              (mat(0.5, "fall_push", 100.0), "Fall after 0.5 m/s push [%]", "{:.1f}", "Oranges"),
              (mat(0.8, "fall_push", 100.0), "Fall after 0.8 m/s push [%]", "{:.0f}", "Oranges")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    for ax, (m, title, fmt, cmap) in zip(axes, panels):
        ax.imshow(m, cmap=cmap, aspect="auto", vmin=0, vmax=m.max() * 1.15)
        ax.grid(False)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                dark = m[i, j] > 0.6 * m.max()
                ax.text(j, i, fmtv(fmt, m[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if dark else INK)
        ax.set_xticks(range(len(CONDS)), list(CONDS))
        ax.set_xlabel("Policy (training condition)")
        ax.set_title(title, color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(range(len(worlds)), wl)
    axes[0].set_ylabel("Evaluation world")
    fig.savefig(FIG / "crosseval.pdf")
    plt.close(fig)
    blocks = [("Forward tracking error [m/s]", 0.5, "err_vx", 1.0, "{:.3f}"),
              ("Fall rate after a 0.5\\,m/s push [\\%]", 0.5, "fall_push", 100.0, "{:.1f}"),
              ("Fall rate after a 0.8\\,m/s push [\\%]", 0.8, "fall_push", 100.0, "{:.0f}")]
    with open(TAB / "crosseval.tex", "w") as f:
        for k, (title, dv, key, scale, fmt) in enumerate(blocks):
            if k:
                f.write("\\midrule\n")
            f.write(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\\n")
            for w, name in zip(worlds, wl):
                cells = [fmtv(fmt, st.mean(float(x[key]) * scale for x in g[(w, dv, c)])) for c in CONDS]
                f.write(f"\\quad {name} & " + " & ".join(cells) + " \\\\\n")


# ---------------------------------------------------------------- sensitivity sweep
def sensitivity() -> None:
    g = defaultdict(list)
    for x in rows(LOGS / "simpat/stage5/sweep.csv"):
        g[(x["param"], float(x["value"]))].append(x)
    nominal = {"friction": 1.0, "solref": 0.02, "mass": 1.0, "kp": 1.0, "gearfric": 1.0, "vin": 14.8, "delay": 1.0,
               "rate": 400.0, "push": 0.5}
    labels = {"friction": "Foot friction coefficient", "solref": "Contact time constant [s]", "mass": "Body mass scale",
              "kp": "Servo gain scale", "gearfric": "Gearbox friction scale", "vin": "Supply voltage [V]",
              "delay": "Command delay [2.5 ms steps]", "rate": "Physics rate [Hz]", "push": "Push size [m/s]"}
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 5.6))
    for ax, p in zip(axes.flat, labels):
        vals = sorted({v for (q, v) in g if q == p} | {nominal[p]})
        for c in CONDS:
            ys, es = [], []
            for v in vals:
                src = g[(p, v)] if (p, v) in g else g[("nominal", 0.0)]
                key = "fall_push" if p == "push" else "err_vx"
                scale = 100.0 if p == "push" else 1.0
                m, s = mean_sd([scale * float(x[key]) for x in src if x["condition"] == c])
                ys.append(m)
                es.append(s)
            ax.errorbar(vals, ys, yerr=es, color=COLORS[c], marker=MARKERS[c], ms=3.5, capsize=1.5, lw=1.2,
                        elinewidth=0.8, label=NAMES[c])
        ax.axvline(nominal[p], color=INK2, lw=0.6, ls=":")
        ax.set_xlabel(labels[p])
        ax.set_ylabel("Fall after push [%]" if p == "push" else "Fwd. tracking error [m/s]")
        if p == "rate":
            ax.set_xscale("log", base=2)
            ax.minorticks_off()
            ax.set_xticks(vals, [f"{v:.0f}" if v != 800 else "" for v in vals])
            ax.set_xticks([800], ["800"], minor=True)
            ax.tick_params(axis="x", which="minor", pad=9)
    handles, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, lab, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "sensitivity.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- throughput
def throughput() -> None:
    d = defaultdict(list)
    for f in ("bench.csv", "bench_rep2.csv", "bench_rep3.csv"):
        for x in rows(LOGS / "simpat/stage5" / f):
            d[(x["task"][7], x["no_rand"], int(x["num_envs"]))].append(float(x["env_step_ms"]))
    envs = [512, 1024, 2048, 4096, 8192]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    lab = {"B": "BAM m5", "C": "Tuned PD (DCMotor)", "D": "Default PD (DCMotor)"}
    for c in "BCD":
        sps = [[n * 1e3 / t for t in d[(c, "1", n)]] for n in envs]
        m = [st.mean(v) for v in sps]
        s = [st.stdev(v) for v in sps]
        ax.errorbar(envs, np.array(m) / 1e3, yerr=np.array(s) / 1e3, color=COLORS[c], marker=MARKERS[c], ms=3.5,
                    capsize=1.5, label=lab[c])
    ax.set_xscale("log", base=2)
    ax.set_xticks(envs, [str(n) for n in envs])
    ax.minorticks_off()
    ax.set_xlabel("Parallel environments")
    ax.set_ylabel("Env. steps per second [x1000]\n(50 Hz policy, 400 Hz physics)")
    legend(ax, loc="upper left")
    fig.savefig(FIG / "throughput.pdf")
    plt.close(fig)
    with open(TAB / "throughput.tex", "w") as f:
        for n in envs:
            cells = []
            for c, m in (("B", "1"), ("C", "1"), ("D", "1"), ("A", "0"), ("C", "0"), ("D", "0")):
                v = d[(c, m, n)]
                cells.append(f"{hu(st.mean(v), 1)} $\\pm$ {hu(st.stdev(v), 1)}")
            ratio = st.mean(d[("B", "1", n)]) / st.mean(d[("C", "1", n)])
            f.write(f"{n} & " + " & ".join(cells) + f" & {hu(ratio, 2)} \\\\\n")


# ---------------------------------------------------------------- terrain
TERRAINS = ["flat", "bumps_0.5cm", "bumps_1cm", "bumps_2cm", "bumps_3cm", "up_2.5deg", "up_5deg", "up_10deg",
            "down_2.5deg", "down_5deg", "down_10deg"]
TLAB = {"flat": "flat", "bumps_0.5cm": "bumps 0.5 cm", "bumps_1cm": "bumps 1 cm", "bumps_2cm": "bumps 2 cm",
        "bumps_3cm": "bumps 3 cm", "up_2.5deg": "up 2.5°", "up_5deg": "up 5°", "up_10deg": "up 10°",
        "down_2.5deg": "down 2.5°", "down_5deg": "down 5°", "down_10deg": "down 10°"}


def terrain_rows(path: Path) -> list[dict]:
    """Terrain rows with every launched robot in the denominator.

    The evaluation scripts exclude robots that fell during the 1 s settle phase (only on bump tiles);
    they are counted here as falls, so each rate is over all robots of the cell.
    """
    out = []
    for x in rows(path):
        n = int(x.get("robots") or x["episodes"])
        s = int(x["settle_falls"])
        tot = n + s
        x = dict(x)
        for k in ("success", "stuck", "partial"):
            x[k] = str(float(x[k]) * n / tot)
        x["fall"] = str((float(x["fall"]) * n + s) / tot)
        x["robots"] = str(tot)
        out.append(x)
    return out


def terrain() -> None:
    newton = terrain_rows(LOGS / "simpat/terrain/terrain_final.csv")
    mj_path = LOGS / "simpat/terrain/mujoco_terrain.csv"
    mj = terrain_rows(mj_path) if mj_path.exists() else []

    def agg(src, feet, t, c, key):
        return mean_sd([float(x[key]) for x in src if x["feet"] == feet and x["terrain"] == t and x["condition"] == c])

    def progress(src, feet, t, c):
        """Mean distance of surviving robots relative to the same policy's flat-tile distance, over seeds."""
        out = []
        for x in src:
            if x["feet"] == feet and x["terrain"] == t and x["condition"] == c:
                flat = next(y for y in src if y["feet"] == feet and y["terrain"] == "flat" and y["policy"] == x["policy"])
                d, d0 = float(x["mean_dist_alive"]), float(flat["mean_dist_alive"])
                out.append(min(d / d0, 9.9) if d == d and d0 > 0 else float("nan"))
        return mean_sd(out)

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True)
    x = np.arange(len(TERRAINS))
    w = 0.16
    for ax, feet in zip(axes, ("box", "mesh")):
        for k, c in enumerate(CONDS):
            m = [100 * agg(newton, feet, t, c, "fall")[0] for t in TERRAINS]
            s = [100 * agg(newton, feet, t, c, "fall")[1] for t in TERRAINS]
            ax.bar(x + (k - 2) * w, m, w * 0.9, yerr=s, color=COLORS[c], label=NAMES[c],
                   error_kw={"elinewidth": 0.6, "capsize": 1, "ecolor": INK2})
        ax.set_ylabel(f"Fall rate [%]\n({feet} feet)")
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)
    axes[1].set_xticks(x, [TLAB[t] for t in TERRAINS], rotation=30, ha="right")
    legend(axes[0], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.28))
    fig.savefig(FIG / "terrain.pdf")
    plt.close(fig)

    def cell(t, c, what):
        if what == "fall":
            m, s = (100 * v for v in agg(newton, "box", t, c, "fall"))
            return f"{hu(m, 0)}$\\pm${hu(s, 0)}"
        if what == "dist":
            pr = progress(newton, "box", t, c)[0]
            d = agg(newton, "box", t, c, "mean_dist_alive")[0]
            return f"{hu(d, 2)} ({hu(pr, 2)})" if pr == pr else "--"
        return f"{hu(100 * agg(newton, 'box', t, c, what)[0], 0)}"

    blocks = [("fall", "Fall rate [\\%] (mean $\\pm$ s.d.\\ over seeds)"), ("stuck", "Stuck [\\%]"),
              ("success", "Success [\\%]"), ("dist", "Distance of survivors [m] (relative to the same policy on the flat tile)")]
    with open(TAB / "terrain.tex", "w") as f:
        for k, (what, title) in enumerate(blocks):
            if k:
                f.write("\\midrule\n")
            f.write(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\\n")
            for t in TERRAINS:
                f.write(f"\\quad {TLAB[t]} & ".replace("°", "$^\\circ$")
                        + " & ".join(cell(t, c, what) for c in CONDS) + " \\\\\n")
    if mj:
        with open(TAB / "terrain_engines.tex", "w") as f:
            for t in TERRAINS:
                cells = []
                for c in CONDS:
                    a = 100 * agg(newton, "box", t, c, "fall")[0]
                    b = 100 * agg(mj, "box", t, c, "fall")[0]
                    cells.append(f"{hu(a, 0)} & {hu(b, 0)}")
                f.write(f"{TLAB[t]} & ".replace("°", "$^\\circ$") + " & ".join(cells) + " \\\\\n")


# ---------------------------------------------------------------- terrain geometry
def terrain_geometry() -> None:
    """Surface plots of four evaluation terrains (same specification as the Isaac tiles)."""
    import sys
    sys.path.insert(0, str(REPO))
    from matplotlib.colors import LightSource
    from sim2sim.simpat_mujoco_terrain import CELL, HALF, heights

    show = [("bumps_1cm", "Bumps, 1 cm"), ("bumps_3cm", "Bumps, 3 cm"), ("up_5deg", "Up-slope, 5°"),
            ("down_5deg", "Down-slope, 5°")]
    half = 3.0  # central 6 m x 6 m
    n = int(round(2 * HALF / CELL)) + 1
    x = np.linspace(-HALF, HALF, n)
    keep = np.abs(x) <= half + 1e-9
    X, Y = np.meshgrid(x[keep], x[keep])
    ls = LightSource(azdeg=315, altdeg=35)
    fig = plt.figure(figsize=(7.0, 2.0))
    for k, (name, title) in enumerate(show):
        h = heights(name)[np.ix_(keep, keep)]
        ax = fig.add_subplot(1, 4, k + 1, projection="3d")
        rgb = ls.shade(h, cmap=plt.get_cmap("Greys_r"), vert_exag=20 if "bumps" in name else 3, blend_mode="soft",
                       vmin=h.min() - 0.3 * (np.ptp(h) + 1e-6), vmax=h.max() + 0.3 * (np.ptp(h) + 1e-6))
        ax.plot_surface(X, Y, h * 100, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False,
                        shade=False)
        ax.set_title(title, color=INK, pad=-2)
        ax.set_xlabel("x [m]", labelpad=-10)
        ax.set_ylabel("y [m]", labelpad=-10)
        ax.set_zlabel("z [cm]", labelpad=-8)
        ax.tick_params(pad=-4, labelsize=5.5)
        ax.set_box_aspect((1, 1, 0.35))
        ax.view_init(elev=32, azim=-60)
    fig.subplots_adjust(left=0.0, right=0.95, wspace=0.08)
    fig.savefig(FIG / "terrain_geometry.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- simulation set-up (Isaac Sim renders)
def setup_scenes() -> None:
    from PIL import Image

    d = FIG / "scenes"
    need = ["robot_front", "robot_side", "training_overview", "tile_bumps_3cm", "tile_up_5deg"]
    if not all((d / f"{n}.png").exists() for n in need):
        return

    def crop(name, box):
        im = Image.open(d / f"{name}.png")
        w, h = im.size
        return np.asarray(im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))))

    panels = [
        (crop("robot_front", (0.36, 0.04, 0.64, 0.72)), "(a) Robinion (front)"),
        (crop("robot_side", (0.36, 0.04, 0.64, 0.72)), "(b) Robinion (side)"),
        (crop("training_overview", (0.0, 0.18, 1.0, 0.92)), "(c) Parallel training scene"),
        (crop("tile_bumps_3cm", (0.0, 0.25, 1.0, 1.0)), "(d) Evaluation tile: bumps 3 cm"),
        (crop("tile_up_5deg", (0.0, 0.25, 1.0, 1.0)), "(e) Evaluation tile: up-slope 5°"),
    ]
    rows = [panels[:3], panels[3:]]
    # Width ratios from the image aspect ratios so every panel in a row has the same height.
    heights = [1.0 / sum(p[0].shape[1] / p[0].shape[0] for p in r) for r in rows]
    fig = plt.figure(figsize=(7.0, 7.0 * sum(heights) + 0.45))
    subs = fig.subfigures(2, 1, height_ratios=heights)
    for sub, r in zip(subs, rows):
        axs = sub.subplots(1, len(r), gridspec_kw={"width_ratios": [p[0].shape[1] / p[0].shape[0] for p in r]})
        for ax, (img, title) in zip(axs, r):
            ax.imshow(img)
            ax.set_title(title, color=INK, fontsize=7.5, pad=3)
            ax.axis("off")
        sub.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.0, wspace=0.03)
    fig.savefig(FIG / "setup.pdf", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- confound checks (m1 world, matched delay)
def checks() -> None:
    g = defaultdict(list)
    for x in rows(LOGS / "simpat/crosseval/crosseval.csv"):
        g[(x["world"], "ref", float(x["push_dv"]), x["condition"])].append(x)
    for x in rows(LOGS / "simpat/stage5/sweep.csv"):
        if x["param"] == "delay" and float(x["value"]) == 0.0:
            g[("B", "delay0", float(x["push_dv"]), x["condition"])].append(x)
    for x in rows(LOGS / "simpat/stage5/extra.csv"):
        kind = "delay0" if x["param"] == "delay" else x["param"]
        g[(x["world"], kind, float(x["push_dv"]), x["condition"])].append(x)
    lines = [("B", "ref", "BAM m5, delay (world \\condB)"), ("B", "delay0", "BAM m5, no delay"),
             ("B", "m1", "BAM m1, delay"), None,
             ("E", "ref", "Tuned PD (world \\textsf{E})"), ("E", "pddelay", "Tuned PD, delay"),
             ("C", "ref", "Tuned PD + DR (world \\condC)"), ("C", "pddelay", "Tuned PD + DR, delay"),
             ("D", "ref", "Default PD + DR (world \\condD)"), ("D", "pddelay", "Default PD + DR, delay")]
    with open(TAB / "checks.tex", "w") as f:
        for ln in lines:
            if ln is None:
                f.write("\\midrule\n")
                continue
            w, kind, name = ln
            cells = []
            for c in CONDS:
                e = st.mean(float(x["err_vx"]) for x in g[(w, kind, 0.5, c)])
                p8 = g[(w, kind, 0.8, c)]
                f8 = [100 * float(x["fall_push"]) for x in p8]
                cells.append(f"{hu(e, 3)} / {hu(st.mean(f8), 0)}$\\pm${hu(st.stdev(f8), 0)}")
            f.write(f"{name} & " + " & ".join(cells) + " \\\\\n")


# ---------------------------------------------------------------- per-seed appendix
def per_seed() -> None:
    g = {}
    for x in rows(LOGS / "simpat/crosseval/crosseval.csv"):
        g[(x["world"], float(x["push_dv"]), x["policy"])] = x
    pols = sorted({k[2] for k in g}, key=lambda p: (p[0], p))
    with open(TAB / "seeds_crosseval.tex", "w") as f:
        for p in pols:
            cells = []
            for w in "ABCDE":
                cells.append(f"{hu(float(g[(w, 0.5, p)]['err_vx']), 3)} & {hu(100 * float(g[(w, 0.8, p)]['fall_push']), 0)}")
            f.write(f"{p} & " + " & ".join(cells) + " \\\\\n")
    t = {}
    for x in terrain_rows(LOGS / "simpat/terrain/terrain_final.csv"):
        if x["feet"] == "box":
            t[(x["terrain"], x["policy"])] = x
    show = ["bumps_1cm", "bumps_2cm", "bumps_3cm", "up_5deg", "up_10deg", "down_5deg"]
    with open(TAB / "seeds_terrain.tex", "w") as f:
        for p in pols:
            f.write(f"{p} & " + " & ".join(f"{hu(100 * float(t[(n, p)]['fall']), 0)}" for n in show) + " \\\\\n")


if __name__ == "__main__":
    # The training curves need the training logs (Zenodo archive); every other figure and table is
    # built from the result CSVs in the repository.
    if (LOGS / "train_v0.7.log").exists() and glob.glob(str(LOGS / "simpat/stage4/simpat-*.log")):
        training()
    else:
        print("training logs not found: skipping the training figure and table")
    servo()
    crosseval()
    sensitivity()
    throughput()
    terrain()
    terrain_geometry()
    setup_scenes()
    per_seed()
    checks()
    print("figures:", sorted(p.name for p in FIG.iterdir()))
    print("tables:", sorted(p.name for p in TAB.iterdir()))
