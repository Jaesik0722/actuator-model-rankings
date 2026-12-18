#!/bin/bash
# SIMPAT cross-evaluation (Isaac): 12 policies in each actuator world, push 0.5 and 0.8 m/s.
cd "${ROBINION_LAB:?set ROBINION_LAB to the robinion-lab checkout}"
mkdir -p logs/simpat/crosseval
for w in A B C D; do for p in "nominal 0" "push 0.8"; do
  set -- $p; tag=${w}_$1_$2
  [ -f logs/simpat/crosseval/$tag.done ] && continue
  echo "$(date '+%F %T') start $tag" >> logs/simpat/crosseval/queue.log
  HEADLESS=1 env -u PYTHONPATH -u AMENT_PREFIX_PATH LD_LIBRARY_PATH= PYTHONPATH=$PWD ~/.local/bin/uv run python \
    sim2sim/simpat_sweep.py --world $w --param $1 --value $2 --out logs/simpat/crosseval/crosseval.csv \
    > logs/simpat/crosseval/$tag.log 2>&1
  rc=$?; echo "$(date '+%F %T') end $tag rc=$rc" >> logs/simpat/crosseval/queue.log
  [ $rc -eq 0 ] && touch logs/simpat/crosseval/$tag.done
done; done
echo "$(date '+%F %T') finished" >> logs/simpat/crosseval/queue.log
