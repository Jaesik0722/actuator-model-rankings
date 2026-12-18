#!/bin/bash
# SIMPAT stage 5 sensitivity sweep (world B), conditions A-D: one process per point; rows appended to
# logs/simpat/stage5/sweep.csv. Condition E is added by stage5_E.sh.
cd "${ROBINION_LAB:?set ROBINION_LAB to the robinion-lab checkout}"
POINTS="nominal:0 friction:0.4 friction:0.6 friction:0.8 friction:1.2 solref:0.01 solref:0.04 mass:0.85 mass:1.15
kp:0.8 kp:1.2 gearfric:0.7 gearfric:1.3 vin:14.0 vin:15.5 vin:16.8 delay:0 delay:2 delay:3
rate:200 rate:800 rate:1000 push:0.35 push:0.65 push:0.8"
for p in $POINTS; do
  k=${p%%:*}; v=${p##*:}; tag=${k}_${v}
  [ -f logs/simpat/stage5/sweep_$tag.done ] && continue
  echo "$(date '+%F %T') start $tag" >> logs/simpat/stage5/sweep_queue.log
  HEADLESS=1 env -u PYTHONPATH -u AMENT_PREFIX_PATH LD_LIBRARY_PATH= PYTHONPATH=$PWD uv run python \
    sim2sim/simpat_sweep.py --param $k --value $v --policies A-s42 A-s43 A-s44 B-s42 B-s43 B-s44 C-s42 C-s43 C-s44 D-s42 D-s43 D-s44 --out logs/simpat/stage5/sweep.csv > logs/simpat/stage5/sweep_$tag.log 2>&1
  rc=$?
  echo "$(date '+%F %T') end $tag rc=$rc" >> logs/simpat/stage5/sweep_queue.log
  [ $rc -eq 0 ] && touch logs/simpat/stage5/sweep_$tag.done
done
echo "$(date '+%F %T') finished" >> logs/simpat/stage5/sweep_queue.log
