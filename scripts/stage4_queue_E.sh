#!/bin/bash
# SIMPAT stage 4 training queue: one run at a time; a finished run leaves a .done marker, so the
# queue can be restarted and skips what is finished. A-s42 is the existing v0.7 run.
cd "${ROBINION_LAB:?set ROBINION_LAB to the robinion-lab checkout}"
RUNS="E:42 E:43 E:44"
declare -A TASK=([A]=SIMPAT-A-BamRand [B]=SIMPAT-B-BamNoRand [C]=SIMPAT-C-TunedPD [D]=SIMPAT-D-DefaultPD [E]=SIMPAT-E-TunedPDNoRand)
mkdir -p logs/simpat/stage4
for r in $RUNS; do
  c=${r%%:*}; s=${r##*:}; name=simpat-$c-s$s
  [ -f logs/simpat/stage4/$name.done ] && continue
  echo "$(date '+%F %T') start $name" >> logs/simpat/stage4/queue.log
  HEADLESS=1 env -u PYTHONPATH -u AMENT_PREFIX_PATH LD_LIBRARY_PATH= PYTHONPATH=$PWD ~/.local/bin/uv run isaaclab train \
    --rl_library rsl_rl --external_callback sim2sim.simpat_tasks.register --task ${TASK[$c]} \
    --num_envs 4096 --max_iterations 12000 --seed $s --run_name $name > logs/simpat/stage4/$name.log 2>&1
  rc=$?
  echo "$(date '+%F %T') end $name rc=$rc" >> logs/simpat/stage4/queue.log
  [ $rc -eq 0 ] && touch logs/simpat/stage4/$name.done
done
echo "$(date '+%F %T') queue finished" >> logs/simpat/stage4/queue.log
