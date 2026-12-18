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

Large files are deposited separately on Zenodo (see *Data*): policy checkpoints, training logs,
raw evaluation logs and the servo bench recordings.

## Checking the tables without a GPU

The result CSVs in `logs/simpat/` are the ones behind the paper. Two commands rebuild and check
them with Python 3 only (plus numpy/matplotlib/scipy for the figures):

```bash
python3 scripts/verify_rankings.py               # key check, Table 5 errors, reversals, leave-one-seed-out, selection
python3 docs/simpat/paper/make_figures.py        # all figures and tables except the training curves
```

The training-curve figure also needs the training logs from the Zenodo archive
(`logs/train_v0.7.log`, `logs/simpat/stage4/`); without them it is skipped.

## Software versions

| Component | Version |
|---|---|
| [robinion-lab](https://github.com/Jaesik0722/robinion-lab) | `659c905` (14 runs); A-s42 see below |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | `9860e2bd` |
| [bam-xseries](https://github.com/Jaesik0722/bam-xseries) (branch `xseries`) | `4febe82` |
| [robinion_description](https://github.com/TKU-AIRO-Lab/robinion_description) | `55ac2c2` |
| Isaac Sim / Newton / MJWarp / MuJoCo | 6.2.0 / 1.8.0.dev0 / 3.15.0 / 3.15.0 |
| rsl-rl-lib / PyTorch / Python | 5.5.1 / 2.11.0 / 3.14 |

Every training run records the exact git state of robinion-lab and Isaac Lab (`git/*.diff` in the
run directory, included in the Zenodo archive).

**A-s42** is the earlier v0.7 run, reused as seed 42 of condition A. It was started from
robinion-lab `82f0210` with uncommitted changes; applying the recorded diff to `82f0210` gives the
tracked sources of `659c905` exactly (three then-untracked files were not recorded). Its recorded
environment and PPO configurations (`params/env.yaml`, `params/agent.yaml`) are identical to those of
A-s43/A-s44 apart from the seed and run name, and the Isaac Lab state is identical.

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
export ROBINION_LAB="$PWD"
```

Follow the robinion-lab README for the Python environment. The overlay replaces
`sim2sim/robinion_mujoco.py` and `sim2sim/run_sim2sim.py` with the versions used for the paper.

## Re-running the simulations

The evaluation scripts **append** rows to the CSVs under `logs/simpat/`, and they skip a step whose
`.done` marker exists. To regenerate the results, first move the shipped `logs/simpat/` away (it is
also in git), so new rows are not mixed with the published ones. Run every script from the
robinion-lab root, in this order:

1. **Servo validation** (stage 3): unzip `servo_bench_logs.zip` from the Zenodo archive inside
   `../bam-xseries` (it creates `logs/<servo>` and `logs/<servo>_processed`), then
   ```bash
   python -m sim2sim.servo_validation --pd-no-delay --out logs/simpat/stage3_nodelay \
       --logs xh540=../bam-xseries/logs/xh540_processed xm540=../bam-xseries/logs/xm540_processed \
              xm430=../bam-xseries/logs/xm430_processed
   ```
   The paper uses the `stage3_nodelay` output (tuned PD fitted without delay, as `DCMotor` has none).
2. **Training** (stage 4, about 5 h per run on one RTX 3090): `bash scripts/stage4_queue.sh` (11 runs)
   and `bash scripts/stage4_queue_E.sh` (3 runs). A-s42 is the reused v0.7 run (see above).
   Or unpack `checkpoints.tar.gz` from Zenodo into `logs/rsl_rl/robinion_velocity/`.
3. **Conditions A–D** (stage 5): `scripts/stage5_crosseval.sh`, `stage5_sweep.sh`,
   `stage5_terrain_mujoco.sh`, `stage5_bench.sh` and `stage5_bench_repeats.sh`. These evaluate
   only the 12 policies of A–D.
4. **Condition E**: `scripts/stage5_E.sh` adds the E policies to worlds A–D and every policy to
   world E, so the cross-evaluation ends with 150 unique rows and the sweep with 375.
5. **Confound controls**: `scripts/stage5_extra.sh` (m1 world, delayed PD worlds, BAM world without
   delay; 135 rows in `extra.csv`) and the zero-delay check of the delayed PD actuator
   (`pd0_check.csv`).
6. Check with `scripts/verify_rankings.py` and rebuild the figures with `make_figures.py`.

Evaluation episodes start with a random heading, so repeated runs differ slightly
(tracking error within about 0.003 m/s, fall rates within a few points).

## Data

Policy checkpoints, training and evaluation logs and servo bench recordings: Zenodo, reserved DOI
https://doi.org/10.5281/zenodo.25367741 (deposit pending).

## License

Code: MIT (`LICENSE`). Data and figures: CC BY 4.0 (`LICENSE-DATA`).
The BAM model and identification pipeline are the work of Duclusaud et al.
([Rhoban/bam](https://github.com/Rhoban/bam), Apache-2.0); please cite their paper as well.
