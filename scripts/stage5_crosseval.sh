#!/bin/bash
# SIMPAT cross-evaluation (Isaac): the 12 policies of conditions A-D in worlds A-D (0.5 m/s push = "nominal 0"
# and 0.8 m/s). Condition E and world E are added by stage5_E.sh; run this script first.
cd "${ROBINION_LAB:?set ROBINION_LAB to the robinion-lab checkout}"
mkdir -p logs/simpat/crosseval
for w in A B C D; do for p in "nominal 0" "push 0.8"; do
  set -- $p; tag=${w}_$1_$2
  [ -f logs/simpat/crosseval/$tag.done ] && continue
  echo "$(date '+%F %T') start $tag" >> logs/simpat/crosseval/queue.log
  HEADLESS=1 env -u PYTHONPATH -u AMENT_PREFIX_PATH LD_LIBRARY_PATH= PYTHONPATH=$PWD uv run python \
    sim2sim/simpat_sweep.py --world $w --param $1 --value $2 --policies A-s42 A-s43 A-s44 B-s42 B-s43 B-s44 C-s42 C-s43 C-s44 D-s42 D-s43 D-s44 \
    --out logs/simpat/crosseval/crosseval.csv \
    > logs/simpat/crosseval/$tag.log 2>&1
  rc=$?; echo "$(date '+%F %T') end $tag rc=$rc" >> logs/simpat/crosseval/queue.log
  [ $rc -eq 0 ] && touch logs/simpat/crosseval/$tag.done
done; done
echo "$(date '+%F %T') finished" >> logs/simpat/crosseval/queue.log
