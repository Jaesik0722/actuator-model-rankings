#!/bin/bash
# Throughput repeats 2 and 3 (repeat 1 is bench.csv).
cd "${ROBINION_LAB:?set ROBINION_LAB to the robinion-lab checkout}"
logs/simpat/stage5_bench.sh 2
logs/simpat/stage5_bench.sh 3
