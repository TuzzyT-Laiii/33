"""结果稿 v47 主文图 3（降本）新增两个面板的输入小表：

- path-emissions.csv（3.2）：各成本路径（碳价 100、不接推理）全部机群的购电排放基准、柔性减排及其比例的中位数，
  2024 年取第三节全量 paired-full（I=0），2030/2035 六条路径取 paired-lc（I=0）；口径同 meeting-restructure facts_v34。
- card-path-downsizing.csv（3.3）：2035 年三条卡价路径下规划阶段减配节省 = 设备节省 × 卡价倍数 m + 供能侧节省（2024 口径），
  与同一供能成本路径下现状柔性节省之比；口径同 v38-restructure facts_v38（m = 0.22 / 0.60 / 1.92）。
用法：python analysis/prepare_fig34_v47.py D:/codex-runs   （需先有 results/fig1-v42-20261130/upper-i0-paired.parquet）
"""
import sys
from pathlib import Path

import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else 'D:/codex-runs')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/fig34-v47-20261130'
OUT.mkdir(parents=True, exist_ok=True)
KEYS = ['grid_id', 'scenario']
PATHS = ['2030-conservative', '2030-moderate', '2030-advanced', '2035-conservative', '2035-moderate', '2035-advanced']

p0 = pd.read_parquet(SRC / 'meeting-restructure-20261120/out/paired-full.parquet',
                     columns=KEYS + ['intensity_of_max', 'V', 'base_em', 'dEm', 'dEm_pct', 'dCap_pct'])
p0 = p0[p0.intensity_of_max.eq(0)].assign(cost_scenario='2024')
lc = pd.read_parquet(SRC / 'meeting-restructure-20261120/out/paired-lc.parquet',
                     columns=KEYS + ['cost_scenario', 'intensity_of_max', 'V', 'base_em', 'dEm', 'dEm_pct', 'dCap_pct'])
lc = lc[lc.intensity_of_max.eq(0)]
both = pd.concat([p0, lc], ignore_index=True)
em = both.groupby('cost_scenario').agg(base_em_kg=('base_em', 'median'), dEm_kg=('dEm', 'median'),
                                       dEm_pct=('dEm_pct', 'median'), dCap_pct=('dCap_pct', 'median'),
                                       pairs=('V', 'size'))
em[['base_em_kg', 'dEm_kg']] *= 1000
ref = p0.set_index(KEYS)
ratio = {cs: (sub.set_index(KEYS).dEm / ref.dEm.reindex(sub.set_index(KEYS).index)).groupby(level=1).median()
         for cs, sub in lc.groupby('cost_scenario')}
em['dEm_ratio_to_2024_by_scenario_min'] = pd.Series({cs: r.min() for cs, r in ratio.items()})
em['dEm_ratio_to_2024_by_scenario_max'] = pd.Series({cs: r.max() for cs, r in ratio.items()})
em = em.loc[['2024'] + PATHS]
em.reset_index().to_csv(OUT / 'path-emissions.csv', index=False, encoding='utf-8-sig')
print(em.round(3).to_string())

up = pd.read_parquet(ROOT / 'results/fig1-v42-20261130/upper-i0-paired.parquet').set_index(KEYS)
up['equip'] = up.V_total - up.V_supply
M = {'2035-advanced': .22, '2035-moderate': .60, '2035-conservative': 1.92}
rows = []
for cs, m in [('2024', 1.0)] + list(M.items()):
    v = (ref.V if cs == '2024' else lc[lc.cost_scenario.eq(cs)].set_index(KEYS).V).reindex(up.index)
    u = up.equip * m + up.V_supply
    t = pd.DataFrame({'downsizing': u, 'flexibility': v, 'ratio': u / v, 'equip_share': 100 * up.equip * m / u})
    for sc, g in t.groupby(level=1):
        rows.append({'case': cs, 'card_price_multiple': m, 'scenario': sc, **g.median().to_dict()})
cp = pd.DataFrame(rows)
cp.to_csv(OUT / 'card-path-downsizing.csv', index=False, encoding='utf-8-sig')
print(cp.groupby('case')[['downsizing', 'flexibility', 'ratio', 'equip_share']].agg(['min', 'max']).round(1).to_string())
