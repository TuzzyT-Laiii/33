"""第四章碳价细扫描（2026-12-03）汇总：抽样网格 × 11 情境 × 4 套供能成本 × 碳价 0–400，不接推理。

输入：服务器 /data3/dataset/ljt/sec4-policy-20261203/sweep-compact.parquet（compact_sweep.py 由 runs.jsonl 生成）。
分母 E0 = 同一网格情境在 2024 成本、碳价 100 下顺序调度的年用电（与 sec4_policy_compare.py 一致）。
输出 results/sec4-policy-20261203/sweep-pairs.parquet 与 sweep-nodes.csv（各成本情景的碳价节点）。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COSTS = ['base-2024', '2030-moderate', '2035-moderate', '2035-advanced']
IMPL = [2., 3., 5.]


def pairs(d):
    d = d[(d.status == 'optimal') & d.cost_scenario.isin(COSTS)]
    key = ['grid_id', 'scenario', 'cost_scenario', 'carbon_price_usd_t']
    w = d.pivot_table(index=key, columns='mode', values=['total_cost_usd', 'emissions_t', 'facility_mwh'], aggfunc='first')
    w.columns = [f'{a}_{b}' for a, b in w.columns]
    w = w.dropna().reset_index()
    yf = d.drop_duplicates(['grid_id', 'scenario']).set_index(['grid_id', 'scenario']).hours.rtruediv(8760.)
    w['yf'] = yf.reindex(pd.MultiIndex.from_frame(w[['grid_id', 'scenario']])).to_numpy()
    e0 = w[(w.cost_scenario == 'base-2024') & (w.carbon_price_usd_t == 100)].set_index(['grid_id', 'scenario'])
    w['E0'] = (e0.facility_mwh_seq * e0.yf).reindex(pd.MultiIndex.from_frame(w[['grid_id', 'scenario']])).to_numpy()
    w = w.dropna(subset=['E0'])
    # 只保留四套成本、全部碳价都齐的网格–情境
    full = w.groupby(['grid_id', 'scenario']).size()
    keep = full[full == full.max()].index
    w = w.set_index(['grid_id', 'scenario']).loc[keep].reset_index()
    w['V'] = (w.total_cost_usd_seq - w.total_cost_usd_joint) * w.yf / w.E0
    w['S'] = w.total_cost_usd_seq * w.yf / w.E0
    w['Em_seq'] = w.emissions_t_seq * w.yf / w.E0 * 1000
    w['dEm'] = (w.emissions_t_seq - w.emissions_t_joint) * w.yf / w.E0 * 1000
    return w[['grid_id', 'scenario', 'cost_scenario', 'carbon_price_usd_t', 'V', 'S', 'Em_seq', 'dEm']]


def nodes(w):
    rows = []
    for c, g in w.groupby('cost_scenario'):
        med = g.groupby('carbon_price_usd_t').V.median()
        t, v = med.index.to_numpy(), med.to_numpy()
        slope = np.diff(v) / np.diff(t)
        half = next((t[i] for i in range(1, len(slope)) if slope[i] <= slope[0] / 2), np.nan)
        row = dict(cost_scenario=c, n_pairs=g[['grid_id', 'scenario']].drop_duplicates().shape[0],
                   V_tau0=v[0], V_tau200=med.get(200.), V_tau400=v[-1], slope0_per100=slope[0] * 100, knee_half_slope=half)
        for impl in IMPL:
            share = g.groupby('carbon_price_usd_t').V.apply(lambda x: (x >= impl).mean())
            row[f'share_ge{impl:g}_tau0'] = share.iloc[0]
            row[f'share_ge{impl:g}_tau400'] = share.iloc[-1]
            # 参与比例达到其 0→400 增量 90% 时的碳价（饱和点）
            gain = share - share.iloc[0]
            tot = gain.iloc[-1]
            row[f'sat90_ge{impl:g}'] = gain.index[np.argmax(gain.to_numpy() >= .9 * tot)] if tot > .005 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--compact', type=Path, required=True)
    ap.add_argument('--grids', type=Path, help='抽样网格 JSON（sample-grids-120.json），只保留其中网格')
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'results/sec4-policy-20261203')
    args = ap.parse_args()
    d = pd.read_parquet(args.compact)
    if args.grids:
        import json
        d = d[d.grid_id.isin(json.loads(args.grids.read_text())['grid_ids'])]
    w = pairs(d)
    w.to_parquet(args.out / 'sweep-pairs.parquet', index=False)
    n = nodes(w)
    n.to_csv(args.out / 'sweep-nodes.csv', index=False, float_format='%.4g')
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(n.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
