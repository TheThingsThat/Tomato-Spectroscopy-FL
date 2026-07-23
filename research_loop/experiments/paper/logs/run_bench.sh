#!/bin/bash
cd "C:/Users/ziyou.tian/Desktop/Tomato Data FL"
export PYTHONPATH=.
PY=.venv-nvflare/Scripts/python.exe
for cfg in "tomato bspline" "milk bspline" "tomato raw" "milk raw"; do
  echo "########## BENCH $cfg  $(date -u +%H:%M:%S) ##########"
  $PY research_loop/exp_020_model_benchmark.py $cfg all 5
done
echo "########## ALL BENCHMARKS DONE $(date -u +%H:%M:%S) ##########"
