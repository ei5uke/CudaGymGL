#!/bin/bash
# Run every benchmark and write results/*.csv (run from the repo root after make)
set -e
mkdir -p results
for env in 0 1 2; do
  ./bench_gpu $env > results/gpu_$env.csv
  ./bench_cpu $env 1 > results/cpu_serial_$env.csv
  ./bench_cpu $env 16 > results/cpu_omp_$env.csv
done
python bench/bench_python.py > results/python.csv
python tests/test_envs.py > results/tests.txt
