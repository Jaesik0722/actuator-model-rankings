#!/bin/bash
# Confound controls (eval only, all 15 policies; run after stage5_E.sh): BAM m1 world; PD worlds with the
# 1-step command delay of the BAM worlds; BAM world without delay; zero-delay equivalence of the delayed PD.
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
# BAM world B without command delay at 0.8 m/s (Table "checks"; the 0.5 m/s point is sweep.csv delay 0).
step delay0_B_0.8 $ISAAC sim2sim/simpat_sweep.py --world B --param delay --value 0 --push-dv 0.8 --out logs/simpat/stage5/extra.csv
# Equivalence check: the delayed PD actuator with zero delay against the DCMotor world E (0.5 m/s).
step pddelay0_E_0.5 $ISAAC sim2sim/simpat_sweep.py --world E --param pddelay --value 0 --push-dv 0.5 --out logs/simpat/stage5/pd0_check.csv
echo "$(date '+%F %T') finished" >> $Q
