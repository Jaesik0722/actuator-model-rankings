#!/bin/bash
# Throughput repeats 2 and 3 (repeat 1 is bench.csv).
cd "${ROBINION_LAB:?set ROBINION_LAB to the robinion-lab checkout}"
bash scripts/stage5_bench.sh 2
bash scripts/stage5_bench.sh 3
