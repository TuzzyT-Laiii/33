#!/usr/bin/env bash
# 两个进程池会合后：停进程、合并压缩
set -euo pipefail
cd /data3/dataset/ljt/sec4-policy-20261203
for f in sweep sweep2; do [[ -f $f.pid ]] && kill -- -$(cat $f.pid) 2>/dev/null || true; done
/data3/dataset/ljt/global-flex-econ-20261103/venv/bin/python compact_sweep.py sweep-compact.parquet sweep/runs.jsonl sweep2/runs.jsonl
ls -la sweep-compact.parquet
