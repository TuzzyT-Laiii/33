"""风光储降本 × 承接推理叠加时的柔性保留率（结果稿 v60 第 3.5 节）。

检验“柔性是算力闲置的暂时红利”：两种压力（闲置被承接推理占用、风光储降本）同时出现时，柔性节省还剩多少、是否相互放大。

输入（--data 目录，服务器 residual-flex-global-20261114 各目录 runs-compact.parquet 的本地副本，见 sec4_supplement_summary.py）：
  full       2024 成本、碳价 100、强度为最大承接量的 0/25/50/75%
  full-lc    ATB 六路径 × 碳价 100 × 强度 0/50%
  full-lc2   ATB 六路径 × 碳价 100 × 强度 25/75%
口径同 sec4_supplement_summary.py：V = 顺序调度 − 联合调度供能成本，按年折算 ÷ E0（2024 成本、不接推理时顺序调度年用电）。
保留率 R = V ÷ 同网格同情境 2024 成本、不接推理时的 V；交互项 = R ÷ (单独降本的 R × 单独承接推理的 R)。
"""
import argparse
from pathlib import Path

import pandas as pd

from sec4_supplement_summary import paired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    base = pd.read_parquet(a.data / 'full.parquet', columns=['grid_id', 'scenario', 'mode', 'status', 'hours', 'facility_mwh',
                                                              'intensity_of_max', 'max_intensity'])
    e0 = base[(base['mode'] == 'seq') & (base.intensity_of_max == 0) & (base.status == 'optimal')]
    e0 = (e0.facility_mwh * 8760 / e0.hours).set_axis(pd.MultiIndex.from_frame(e0[['grid_id', 'scenario']])).rename('E0')
    max_int = base.groupby('scenario').max_intensity.first()

    d = pd.concat([paired(a.data / 'full.parquet', 'base-2024', 100.), paired(a.data / 'full-lc.parquet'),
                   paired(a.data / 'full-lc2.parquet')])
    d = d.join(e0, on=['grid_id', 'scenario'])
    d['V'] = (d.seq - d.joint) / d.E0
    d['V_pct'] = 100 * (d.seq - d.joint) / d.seq
    ref = d[(d.cost_scenario == 'base-2024') & (d.intensity_of_max == 0)].set_index(['grid_id', 'scenario']).V.rename('V_ref')
    d = d.join(ref, on=['grid_id', 'scenario'])
    d['R'] = d.V / d.V_ref
    d['occupancy'] = d.intensity_of_max * d.scenario.map(max_int)   # 被推理占用的平均闲置比例，完全争用时 R = 1 − occupancy

    idx = ['grid_id', 'scenario', 'cost_scenario', 'intensity_of_max']
    r = d.set_index(idx).R
    rc = r.xs(0.0, level='intensity_of_max').rename('R_cost')
    ri = r.xs('base-2024', level='cost_scenario').rename('R_inference')
    x = r.reset_index().join(rc, on=['grid_id', 'scenario', 'cost_scenario']).join(ri, on=['grid_id', 'scenario', 'intensity_of_max'])
    d['interaction'] = (x.R / (x.R_cost * x.R_inference)).to_numpy()

    g = d.groupby(['cost_scenario', 'intensity_of_max'])
    grid = pd.DataFrame({'pairs': g.size(), 'R_median': g.R.median(), 'V_median': g.V.median(), 'V_p10': g.V.quantile(.1),
                         'V_pct_median': g.V_pct.median(), 'share_positive': g.V.apply(lambda s: (s > 0).mean()),
                         'interaction_median': g.interaction.median()}).reset_index()
    grid.to_csv(a.out / 'retention-cost-x-inference.csv', index=False)

    g = d.groupby(['scenario', 'cost_scenario', 'intensity_of_max'])
    by = pd.DataFrame({'pairs': g.size(), 'R_median': g.R.median(), 'R_p10': g.R.quantile(.1),
                       'full_contention_R': 1 - g.occupancy.first(), 'V_median': g.V.median(), 'V_p10': g.V.quantile(.1),
                       'V_pct_median': g.V_pct.median(), 'interaction_median': g.interaction.median()}).reset_index()
    by.to_csv(a.out / 'retention-by-scenario.csv', index=False)

    corner = by[(by.cost_scenario == '2035-advanced') & (by.intensity_of_max == .75)]
    print(f'配对数 {len(d):,}，V>0 比例 {(d.V > 0).mean():.4f}，最小 V {d.V.min():.2e}')
    print(grid.pivot(index='cost_scenario', columns='intensity_of_max', values='R_median').round(3).to_string())
    print('最不利组合（2035 乐观 × 最大承接量 75%）：')
    print(corner.drop(columns=['cost_scenario', 'intensity_of_max']).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
