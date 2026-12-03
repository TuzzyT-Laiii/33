"""第四章重构（2026-12-03）：碳价下柔性节省与供能成本、闲置算力承接推理净收入的量级比较。

口径：
- 全球 4,842 网格 × 11 情境，规划边界、经济最优、接入容量费 120 美元/kW·年（第三节全球模型）。
- 碳价 0/100/200 美元/吨 × 供能成本（2024 与 ATB 2025 六条路径）× 推理强度为上限的 0、50%。
- 金额一律 ÷ 同一分母 E0（不接推理、碳价 100、2024 成本下顺序调度的年用电），单位美元/MWh。
- 柔性节省 V = 顺序调度 − 联合调度的供能成本；供能成本 S = 不做柔性（顺序调度、不接推理）的供能成本。
- 承接推理净收入 N = 2.9 美元/GPU·时 × 售出 GPU·时（上限 50% 层，与地点无关）
  − 额外供能成本（同网格同碳价同成本路径下顺序调度 I=0.5 与 I=0 的差，按 GPU 口径 energy_scale 折算）。
  只有 9 个 GPU 情境有此项；售价在各年份保持不变，另报“售价降到多少时 N 与 V 相当”。
- 输入：D:/codex-runs/sec4-card-inference-20261118/data 的 full*.parquet（PR #80、#83 服务器结果）。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path('D:/codex-runs/sec4-card-inference-20261118/data')
FILES = ['full.parquet', 'full-carbon.parquet', 'full-lc.parquet', 'full-cross.parquet']
COLS = ['grid_id', 'scenario', 'mode', 'status', 'continent', 'carbon_t_mwh', 'hours', 'cost_scenario',
        'carbon_price_usd_t', 'intensity_of_max', 'total_cost_usd', 'cost_carbon', 'cost_grid_energy',
        'emissions_t', 'facility_mwh', 'grid_mwh', 'battery_mwh', 'pv_mw', 'wind_mw']
PRICE = 2.9
COSTS = ['base-2024', '2030-conservative', '2030-moderate', '2030-advanced',
         '2035-conservative', '2035-moderate', '2035-advanced']


def load():
    parts = []
    for n in FILES:
        import pyarrow.parquet as pq
        names = pq.read_schema(DATA / n).names
        d = pd.read_parquet(DATA / n, columns=[c for c in COLS if c in names])
        if 'cost_scenario' not in d:
            d['cost_scenario'] = 'base-2024'
        if 'carbon_price_usd_t' not in d:
            d['carbon_price_usd_t'] = 100.
        d['cost_scenario'] = d.cost_scenario.fillna('base-2024')
        d = d[(d.status == 'optimal') & d.intensity_of_max.isin([0., 0.5])]
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d['year_factor'] = 8760. / d.hours
    return d


def build(d, sell):
    key = ['grid_id', 'scenario', 'cost_scenario', 'carbon_price_usd_t', 'intensity_of_max']
    val = ['total_cost_usd', 'emissions_t', 'facility_mwh', 'grid_mwh', 'cost_carbon', 'battery_mwh', 'pv_mw', 'wind_mw']
    w = d.pivot_table(index=key, columns='mode', values=val, aggfunc='first')
    w.columns = [f'{a}_{b}' for a, b in w.columns]
    w = w.reset_index()
    meta = d.drop_duplicates(['grid_id', 'scenario'])[['grid_id', 'scenario', 'continent', 'carbon_t_mwh', 'year_factor']]
    w = w.merge(meta, on=['grid_id', 'scenario'], how='left')
    e0 = w[(w.cost_scenario == 'base-2024') & (w.carbon_price_usd_t == 100) & (w.intensity_of_max == 0)]
    e0 = e0.assign(E0=e0.facility_mwh_seq * e0.year_factor)[['grid_id', 'scenario', 'E0']]
    w = w.merge(e0, on=['grid_id', 'scenario'], how='inner')
    yf = w.year_factor
    w['V'] = (w.total_cost_usd_seq - w.total_cost_usd_joint) * yf / w.E0
    w['S'] = w.total_cost_usd_seq * yf / w.E0
    w['Em_seq'] = w.emissions_t_seq * yf / w.E0 * 1000          # kg/MWh
    w['dEm'] = (w.emissions_t_seq - w.emissions_t_joint) * yf / w.E0 * 1000
    w['carbon_cost_seq'] = w.cost_carbon_seq * yf / w.E0
    w['bat_h_seq'] = w.battery_mwh_seq / (w.facility_mwh_seq / (8760. / yf))  # 储能时长（小时，相对平均负荷）

    i0 = w[w.intensity_of_max == 0].set_index(['grid_id', 'scenario', 'cost_scenario', 'carbon_price_usd_t'])
    i5 = w[w.intensity_of_max == 0.5].set_index(['grid_id', 'scenario', 'cost_scenario', 'carbon_price_usd_t'])
    out = i0[['continent', 'carbon_t_mwh', 'E0', 'V', 'S', 'Em_seq', 'dEm', 'carbon_cost_seq', 'bat_h_seq']].copy()
    out['V50'] = i5.V.reindex(out.index)
    out['dEm50'] = i5.dEm.reindex(out.index)
    extra = (i5.total_cost_usd_seq - i0.total_cost_usd_seq.reindex(i5.index)) * i5.year_factor
    s = sell[sell.tier == 'real_50'].set_index(['grid_id', 'scenario'])
    idx2 = out.index.droplevel([2, 3])
    rev = s.revenue_usd_year.reindex(idx2).to_numpy()
    scale = s.energy_scale.reindex(idx2).to_numpy()
    out['rev50'] = rev / out.E0
    out['extra50'] = extra.reindex(out.index).to_numpy() * scale / out.E0
    out['N50'] = out.rev50 - out.extra50
    out['gpu_h_per_mwh'] = s.sold_gpu_hours_year.reindex(idx2).to_numpy() / out.E0
    # 推理售价降到多少（美元/GPU·时）时，承接推理净收入只与不接推理时的柔性节省相当
    out['p_equal'] = (out.V + out.extra50) / out.gpu_h_per_mwh
    return out.reset_index()


def q(x, p):
    return float(np.nanquantile(x, p)) if len(x) else np.nan


def summarize(o):
    rows = []
    for (c, tau), g in o.groupby(['cost_scenario', 'carbon_price_usd_t']):
        gp = g[g.N50.notna()]
        rows.append(dict(cost_scenario=c, carbon=tau, n=len(g),
                         S_med=g.S.median(), V_med=g.V.median(), V_p10=q(g.V, .1), V_p90=q(g.V, .9),
                         V_share_S_med=(g.V / g.S).median() * 100,
                         V50_med=g.V50.median(), N50_med=gp.N50.median(), N50_p10=q(gp.N50, .1), N50_p90=q(gp.N50, .9),
                         V_over_N50_med=(gp.V / gp.N50).median() * 100,
                         V_over_N50_p90=q(gp.V / gp.N50, .9) * 100,
                         p_equal_med=gp.p_equal.median(), p_equal_p90=q(gp.p_equal, .9),
                         Em_seq_med=g.Em_seq.median(), dEm_med=g.dEm.median(),
                         dEm_share_med=(g.dEm / g.Em_seq).median() * 100,
                         bat_h_med=g.bat_h_seq.median()))
    return pd.DataFrame(rows)


def by_scenario(o):
    rows = []
    for (sc, c, tau), g in o.groupby(['scenario', 'cost_scenario', 'carbon_price_usd_t']):
        rows.append(dict(scenario=sc, cost_scenario=c, carbon=tau, S_med=g.S.median(), V_med=g.V.median(),
                         V_share_S_med=(g.V / g.S).median() * 100, V50_med=g.V50.median(), N50_med=g.N50.median(),
                         V_over_N50_med=(g.V / g.N50).median() * 100, p_equal_med=g.p_equal.median(),
                         dEm_med=g.dEm.median(), Em_seq_med=g.Em_seq.median()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sell', type=Path, default=Path(__file__).resolve().parents[1]
                    / 'results/sell-inference-tiers-20261115/sell-inference-global.parquet')
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'results/sec4-policy-20261203')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = load()
    sell = pd.read_parquet(args.sell)
    o = build(d, sell)
    o.to_parquet(args.out / 'sec4-policy-pairs.parquet', index=False)
    s = summarize(o)
    s.to_csv(args.out / 'sec4-policy-summary.csv', index=False, float_format='%.4g')
    by_scenario(o).to_csv(args.out / 'sec4-policy-by-scenario.csv', index=False, float_format='%.4g')
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(s.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
