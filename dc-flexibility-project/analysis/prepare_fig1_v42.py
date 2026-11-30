"""图 1（结果稿 v42）新增面板的输入数据：从本地补算目录抽出不接推理（I=0）的逐格小表，存进仓库。

- sec1-env-i0.parquet：第三节配对结果 I=0 的减排与电网接入容量（facts_v34 口径，meeting-restructure-20261120/out/paired-full）。
- upper-i0-paired.parquet：规划阶段“允许增减卡 + 联合调度”全球结果（upper-flex-20261121，v38 起 1.4 节口径）。
- add-card-global.csv：全球角点 294 格 × 11 情境的加卡比例（card-price-sensitivity-20261110 global-corner）。
用法：python analysis/prepare_fig1_v42.py D:/codex-runs
"""
import sys
from pathlib import Path

import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else 'D:/codex-runs')
OUT = Path(__file__).resolve().parents[1] / 'results/fig1-v42-20261130'
OUT.mkdir(parents=True, exist_ok=True)

p = pd.read_parquet(SRC / 'meeting-restructure-20261120/out/paired-full.parquet')
p = p[p.intensity_of_max.eq(0)]
assert len(p) == 4842 * 11
cols = ['grid_id', 'scenario', 'V', 'Vpct', 'base_cost', 'base_em', 'dEm', 'dEm_pct', 'dCap_pct', 'dCap_mw_per_mw',
        'cap_seq_peak', 'cap_joint_peak', 'grid_share_seq', 'carbon_t_mwh', 'wind_share', 'continent']
p[cols].to_parquet(OUT / 'sec1-env-i0.parquet', index=False)

u = pd.read_parquet(SRC / 'upper-flex-20261121/upper-i0-paired.parquet')
assert len(u) == 4842 * 11 and u.V_total.notna().all()
u.to_parquet(OUT / 'upper-i0-paired.parquet', index=False)

x = pd.read_parquet(SRC / 'card-price-sensitivity-20261110/analysis-1111/global-x.parquet')
a = x[x['mode'].eq('add')].assign(adds=lambda t: t.extra_task_mw > 1e-3)
a.groupby(['m', 'idle_scale']).agg(share_adding=('adds', 'mean'), n=('adds', 'size'),
                                   n_grids=('region', 'nunique')).reset_index() \
    .to_csv(OUT / 'add-card-global.csv', index=False, encoding='utf-8-sig')
print(open(OUT / 'add-card-global.csv', encoding='utf-8-sig').read())
