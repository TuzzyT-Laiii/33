"""图 1（结果稿 v42）新增面板的输入数据：从本地补算目录抽出不接推理（I=0）的逐格小表，存进仓库。

- sec1-env-i0.parquet：第三节配对结果 I=0 的减排与电网接入容量（facts_v34 口径，meeting-restructure-20261120/out/paired-full）。
- upper-i0-paired.parquet：规划阶段“允许增减卡 + 联合调度”全球结果（upper-flex-20261121，v38 起 1.4 节口径）。
- add-card-*.csv、standby-per-mw.csv：全球角点 294 格 × 11 情境的加卡比例（global-corner 与 12-01 补算的 global-corner-m2）、
  八城市加卡检验、各情境待机功耗（图 1g）。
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

# 全球角点加卡检验（card-price-sensitivity-20261110）：卡价 1%、3% 取 global-corner（11 情境 × 294 格完整）；
# 0.5%、2% 取 12-01 补算的 global-corner-m2（原 global-corner 中途重启后这两档只剩 A-HPC 与 117 格 C-SAI）。
CP = SRC / 'card-price-sensitivity-20261110'
g1 = pd.read_parquet(CP / 'global-corner/runs.parquet')
g2 = pd.read_parquet(CP / 'global-corner-m2/runs.parquet')
key = ['region', 'scenario', 'mode', 'm', 'idle_scale']
old = g1[g1.m.isin([.005, .02])].set_index(key).extra_task_mw
chk = pd.concat([old, g2.set_index(key).extra_task_mw.reindex(old.index)], axis=1, keys=['old', 'new'])
assert (chk.new - chk.old).abs().max() < 1e-3, '补算与原结果不一致'
print('补算与原结果重叠', len(chk), '个 LP，最大差', (chk.new - chk.old).abs().max())
runs = pd.concat([g1[g1.m.isin([.01, .03])], g2[g2.m.isin([.005, .02])]], ignore_index=True)
a = runs[runs['mode'].eq('add')].assign(adds=lambda t: t.extra_task_mw > 1e-3, use=lambda t: t.scenario.str[2:])
assert a.groupby(['m', 'idle_scale']).size().eq(294 * 11).all()
a.groupby(['m', 'idle_scale']).agg(share_adding=('adds', 'mean'), n=('adds', 'size'),
                                   n_grids=('region', 'nunique')).reset_index() \
    .to_csv(OUT / 'add-card-global.csv', index=False, encoding='utf-8-sig')
print(open(OUT / 'add-card-global.csv', encoding='utf-8-sig').read())

# 图 1g：按用途的加卡比例与每承接 1 MW 柔性任务的待机功耗
a.groupby(['use', 'm', 'idle_scale']).agg(share_adding=('adds', 'mean'), n=('adds', 'size'),
                                           scenarios=('scenario', 'nunique')).reset_index() \
    .to_csv(OUT / 'add-card-global-by-use.csv', index=False, encoding='utf-8-sig')
a.groupby(['scenario', 'm', 'idle_scale']).agg(share_adding=('adds', 'mean'), n=('adds', 'size')).reset_index() \
    .to_csv(OUT / 'add-card-global-by-scenario.csv', index=False, encoding='utf-8-sig')
a.groupby('scenario').idle_per_mw_full.median().rename('standby_mw_per_mw').reset_index() \
    .to_csv(OUT / 'standby-per-mw.csv', index=False, encoding='utf-8-sig')
# 卡价 0.2–2 倍：八城市加卡检验（sec4-supplement-20261118，PR #83）
city = pd.read_csv(SRC / 'sec4-card-inference-20261118/worktree/dc-flexibility-project/results/'
                         'sec4-supplement-20261118/card-city/add-cases.csv')
city.groupby(['m', 'idle_scale']).agg(cases=('cases', 'sum'), cases_adding=('cases_adding_cards', 'sum')) \
    .reset_index().to_csv(OUT / 'add-card-city.csv', index=False, encoding='utf-8-sig')
