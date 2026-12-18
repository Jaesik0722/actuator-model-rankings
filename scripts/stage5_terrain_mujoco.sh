#!/bin/bash
# Terrain test (Isaac Lab / Newton contacts) and CPU MuJoCo transfer for conditions A-D.
# Condition E is added by stage5_E.sh; run this script first.
cd "${ROBINION_LAB:?set ROBINION_LAB to the robinion-lab checkout}"
P4="A-s42 A-s43 A-s44 B-s42 B-s43 B-s44 C-s42 C-s43 C-s44 D-s42 D-s43 D-s44"
Q=logs/simpat/stage5_terrain_mujoco_queue.log; L=logs/simpat/stage5_terrain_mujoco; mkdir -p $L logs/simpat/terrain
ISAAC="env -u PYTHONPATH -u AMENT_PREFIX_PATH LD_LIBRARY_PATH= PYTHONPATH=$PWD HEADLESS=1 uv run python"
step() { local tag=$1; shift; [ -f $L/$tag.done ] && return
  echo "$(date '+%F %T') start $tag" >> $Q; "$@" > $L/$tag.log 2>&1; rc=$?
  echo "$(date '+%F %T') end $tag rc=$rc" >> $Q; [ $rc -eq 0 ] && touch $L/$tag.done; }
for f in box mesh; do
  step tr_$f $ISAAC sim2sim/simpat_terrain.py --feet $f --policies $P4 --out logs/simpat/terrain/terrain_final.csv
done
for d in 0.5 0.8; do
  step mj_$d .venv/bin/python -m sim2sim.simpat_mujoco_eval --push-dv $d --policies $P4 --out logs/simpat/crosseval/mujoco.csv
done
for f in box mesh; do
  step mjt_$f .venv/bin/python -m sim2sim.simpat_mujoco_terrain --feet $f --policies $P4 --out logs/simpat/terrain/mujoco_terrain.csv
done
echo "$(date '+%F %T') finished" >> $Q
