#!/bin/bash
# SIMPAT stage 5 throughput sweep: one process per point; results appended to logs/simpat/stage5/bench.csv.
# "nr" = physical randomization removed (actuator model is the only difference), "dr" = as trained.
cd "${ROBINION_LAB:?set ROBINION_LAB to the robinion-lab checkout}"
REP=${1:-1}  # repeat index; repeat 1 wrote bench.csv
OUT=logs/simpat/stage5/bench.csv; [ $REP -gt 1 ] && OUT=logs/simpat/stage5/bench_rep$REP.csv
Q=logs/simpat/stage5/bench_queue.log; [ $REP -gt 1 ] && Q=logs/simpat/stage5/bench_rep${REP}_queue.log
declare -A TASK=([A]=SIMPAT-A-BamRand [B]=SIMPAT-B-BamNoRand [C]=SIMPAT-C-TunedPD [D]=SIMPAT-D-DefaultPD)
POINTS="B:nr C:nr D:nr A:dr C:dr D:dr"
for n in 512 1024 2048 4096 8192; do
  for p in $POINTS; do
    c=${p%%:*}; m=${p##*:}; flag=""; [ $m = nr ] && flag="--no-rand"
    ck=$(ls -d logs/rsl_rl/robinion_velocity/*simpat-$c-s43)/model_11999.pt
    echo "$(date '+%F %T') start $c $m $n" >> $Q
    HEADLESS=1 env -u PYTHONPATH -u AMENT_PREFIX_PATH LD_LIBRARY_PATH= PYTHONPATH=$PWD ~/.local/bin/uv run python \
      sim2sim/simpat_bench.py --task ${TASK[$c]} --checkpoint $ck --num_envs $n $flag \
      --out $OUT > logs/simpat/stage5/bench_r${REP}_${c}_${m}_${n}.log 2>&1
    echo "$(date '+%F %T') end $c $m $n rc=$?" >> $Q
  done
done
echo "$(date '+%F %T') finished" >> $Q
