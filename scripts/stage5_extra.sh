#!/bin/bash
# Review extras (eval only, all 15 policies): BAM m1 world; PD worlds with the 1-step command delay of the BAM worlds.
cd "${ROBINION_LAB:?set ROBINION_LAB to the robinion-lab checkout}"
Q=logs/simpat/stage5_extra_queue.log; L=logs/simpat/stage5_extra; mkdir -p $L
ISAAC="env -u PYTHONPATH -u AMENT_PREFIX_PATH LD_LIBRARY_PATH= PYTHONPATH=$PWD HEADLESS=1 uv run python"
step() { local tag=$1; shift; [ -f $L/$tag.done ] && return
  echo "$(date '+%F %T') start $tag" >> $Q; "$@" > $L/$tag.log 2>&1; rc=$?
  echo "$(date '+%F %T') end $tag rc=$rc" >> $Q; [ $rc -eq 0 ] && touch $L/$tag.done; }
for d in 0.5 0.8; do
  step m1_B_$d $ISAAC sim2sim/simpat_sweep.py --world B --param m1 --value 0 --push-dv $d --out logs/simpat/stage5/extra.csv
  for w in C D E; do
    step pddelay1_${w}_$d $ISAAC sim2sim/simpat_sweep.py --world $w --param pddelay --value 1 --push-dv $d --out logs/simpat/stage5/extra.csv
  done
done
echo "$(date '+%F %T') finished" >> $Q
