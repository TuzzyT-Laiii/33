#!/usr/bin/env bash
# 第四章碳价细扫描（2026-12-03）：抽样 200 网格 × 11 情境 × 5 套供能成本 × 碳价 11 档，不接推理；可续跑
set -euo pipefail
D=/data3/dataset/ljt/sec4-policy-20261203
C=/data3/dataset/ljt/residual-flex-global-20261114
R=/data3/dataset/ljt/global-flex-econ-20261103
cd "$D"
if [[ -f sweep2.pid ]] && kill -0 "$(cat sweep2.pid)" 2>/dev/null; then echo "running $(cat sweep2.pid)"; exit 1; fi
export COPT_LICENSE_DIR=$R/license OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_CACHE_DIR=$D/numba-cache
setsid nohup nice -n 10 "$R/venv/bin/python" -u $C/code/residual_flex_global.py --config "$R/project/analysis/global-flex-econ-20261103.json" \
  --project "$R/project" --asi $C/inputs/asi-D-INF-native-hourly.parquet --out sweep2 --workers "${1:-180}" --max-table $C/max-intensity.csv \
  --grid-ids sample-grids-120-rev.json --cost-scenarios cost-sweep-4.json --carbon 0,25,50,75,100,125,150,200,250,300,400 --intensities 0 >> sweep2.log 2>&1 < /dev/null &
echo $! > sweep2.pid
echo "started $(cat sweep2.pid)"
