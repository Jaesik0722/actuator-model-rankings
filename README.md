# actuator-model-rankings

Code and result data for the paper

> **How Actuator Model Choice Changes Policy Rankings in Humanoid Locomotion Simulation**

We train walking policies for the Robinion v2 humanoid under five actuator-model conditions
(3 seeds each) and evaluate every policy in every actuator world, in Isaac Lab (Newton/MJWarp)
and MuJoCo.

| Condition | Actuator model in training | Physical domain randomization |
|---|---|---|
| A | BAM `m5` (identified servo model) | yes (incl. supply voltage and delay) |
| B | BAM `m5` | no |
| C | tuned PD (`DCMotor`, fitted to the bench data) | yes |
| D | default PD | yes |
| E | tuned PD | no |

## Contents

```
sim2sim/            SIMPAT tasks, evaluation, sweeps, terrain, servo validation, MuJoCo model
scripts/            queue scripts that produced every result file (stage 4 training, stage 5 evals)
assets/             robonionv2_meshfeet.usda (mesh-foot variant used by the terrain test)
logs/simpat/        result tables (CSV/JSON) behind every figure and table of the paper
docs/simpat/paper/  make_figures.py and the rendered simulation scenes
```

Large files are archived separately on Zenodo (see *Data*): policy checkpoints, training logs,
raw evaluation logs and the servo bench recordings.

## Software versions

| Component | Version |
|---|---|
| [robinion-lab](https://github.com/Jaesik0722/robinion-lab) | `659c905` (conditions B–E, A-s43/44); v0.7 = A-s42 was trained at `82f0210` |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | `9860e2bd` |
| [bam-xseries](https://github.com/Jaesik0722/bam-xseries) (branch `xseries`) | `4febe82` |
| [robinion_description](https://github.com/TKU-AIRO-Lab/robinion_description) | `55ac2c2` |
| Isaac Sim / Newton / MJWarp / MuJoCo | 6.2.0 / 1.8.0.dev0 / 3.15.0 / 3.15.0 |
| rsl-rl-lib / PyTorch / Python | 5.5.1 / 2.11.0 / 3.14 |

Every training run also records the exact git state of robinion-lab and Isaac Lab
(`git/*.diff` in the run directory, included in the Zenodo archive).

## Setup

Check out the repositories side by side and copy this repository over robinion-lab:

```
<workspace>/
├── robinion-lab/            # git checkout 659c905, then overlay this repository
├── bam-xseries/             # branch xseries
├── robinion_description/
└── ../IsaacLab/             # 9860e2bd
```

```bash
cd <workspace>/robinion-lab
git checkout 659c905
rsync -a --exclude .git --exclude README.md --exclude 'LICENSE*' ../actuator-model-rankings/ .
```

Follow the robinion-lab README for the Python environment. The overlay replaces
`sim2sim/robinion_mujoco.py` and `sim2sim/run_sim2sim.py` with the versions used for the paper.

## Reproducing

Run every script from the robinion-lab root with `ROBINION_LAB` set to it.

1. **Train** (stage 4, about 5 h per run on one GPU):
   `ROBINION_LAB=$PWD bash scripts/stage4_queue.sh` and `scripts/stage4_queue_E.sh`.
   Or download the checkpoints from Zenodo into `logs/rsl_rl/robinion_velocity/`.
2. **Evaluate** (stage 5): `scripts/stage5_crosseval.sh`, `stage5_sweep.sh`, `stage5_bench.sh`,
   `stage5_bench_repeats.sh`, `stage5_E.sh`, `stage5_extra.sh`. Terrain and MuJoCo commands are in
   the docstrings of `sim2sim/simpat_terrain.py`, `simpat_mujoco_eval.py` and `simpat_mujoco_terrain.py`.
3. **Servo validation** (stage 3): `python -m sim2sim.servo_validation` with the bench logs
   (see its docstring).
4. **Figures and tables**: `.venv/bin/python docs/simpat/paper/make_figures.py`. The training-curve
   figure also needs the training logs from Zenodo (`logs/train_v0.7.log`, `logs/simpat/stage4/`).

Evaluation episodes start with a random heading, so repeated runs differ slightly
(tracking error within about 0.003 m/s, fall rates within a few points).

## Data

Zenodo: *DOI added at release*.

## License

Code: MIT (`LICENSE`). Data and figures: CC BY 4.0 (`LICENSE-DATA`).
The BAM model and identification pipeline are the work of Duclusaud et al.
([Rhoban/bam](https://github.com/Rhoban/bam), Apache-2.0); please cite their paper as well.
