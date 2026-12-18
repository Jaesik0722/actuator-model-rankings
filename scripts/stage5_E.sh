#!/bin/bash
# SIMPAT condition E evaluation: append E rows to the existing result files (same protocols).
cd "${ROBINION_LAB:?set ROBINION_LAB to the robinion-lab checkout}"
Q=logs/simpat/stage5_E_queue.log; L=logs/simpat/stage5_E; mkdir -p $L
EP="E-s42 E-s43 E-s44"
ALL="A-s42 A-s43 A-s44 B-s42 B-s43 B-s44 C-s42 C-s43 C-s44 D-s42 D-s43 D-s44 E-s42 E-s43 E-s44"
ISAAC="env -u PYTHONPATH -u AMENT_PREFIX_PATH LD_LIBRARY_PATH= PYTHONPATH=$PWD HEADLESS=1 uv run python"
step() {  # tag, command...
  local tag=$1; shift
  [ -f $L/$tag.done ] && return
  echo "$(date '+%F %T') start $tag" >> $Q
  "$@" > $L/$tag.log 2>&1; rc=$?
  echo "$(date '+%F %T') end $tag rc=$rc" >> $Q
  [ $rc -eq 0 ] && touch $L/$tag.done
}
# 1. cross-evaluation: E policies in worlds A-D, all policies in world E
for w in A B C D E; do
  pols=$EP; [ $w = E ] && pols=$ALL
  for p in "nominal 0" "push 0.8"; do set -- $p
    step xe_${w}_$1_$2 $ISAAC sim2sim/simpat_sweep.py --world $w --param $1 --value $2 --policies $pols \
      --out logs/simpat/crosseval/crosseval.csv
  done
done
# 2. sensitivity sweep (B world), E policies
for p in nominal:0 friction:0.4 friction:0.6 friction:0.8 friction:1.2 solref:0.01 solref:0.04 mass:0.85 mass:1.15 \
         kp:0.8 kp:1.2 gearfric:0.7 gearfric:1.3 vin:14.0 vin:15.5 vin:16.8 delay:0 delay:2 delay:3 \
         rate:200 rate:800 rate:1000 push:0.35 push:0.65 push:0.8; do
  k=${p%%:*}; v=${p##*:}
  step sw_${k}_$v $ISAAC sim2sim/simpat_sweep.py --param $k --value $v --policies $EP --out logs/simpat/stage5/sweep.csv
done
# 3. Newton terrain (paper protocol), E policies
for f in box mesh; do
  step tr_$f $ISAAC sim2sim/simpat_terrain.py --feet $f --policies $EP --out logs/simpat/terrain/terrain_final.csv
done
# 4. CPU MuJoCo: cross-eval and terrain, E policies
for d in 0.5 0.8; do
  step mj_$d .venv/bin/python -m sim2sim.simpat_mujoco_eval --push-dv $d --policies $EP --out logs/simpat/crosseval/mujoco.csv
done
for f in box mesh; do
  step mjt_$f .venv/bin/python -m sim2sim.simpat_mujoco_terrain --feet $f --policies $EP --out logs/simpat/terrain/mujoco_terrain.csv
done
echo "$(date '+%F %T') finished" >> $Q
