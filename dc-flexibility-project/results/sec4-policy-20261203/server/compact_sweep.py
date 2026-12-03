"""碳价细扫描 runs.jsonl（可多个进程池）→ 去重后的紧凑 parquet（只留第四章需要的列）。
用法：python compact_sweep.py out.parquet sweep/runs.jsonl sweep2/runs.jsonl"""
import json, sys
import pandas as pd
cols = ['grid_id', 'scenario', 'mode', 'status', 'continent', 'hours', 'cost_scenario', 'carbon_price_usd_t',
        'total_cost_usd', 'cost_carbon', 'emissions_t', 'facility_mwh', 'grid_mwh', 'battery_mwh', 'pv_mw', 'wind_mw', 'max_residual']
rows = []
for f in sys.argv[2:]:
    for line in open(f, encoding='utf-8'):
        r = json.loads(line)
        rows.append({c: r.get(c) for c in cols})
d = pd.DataFrame(rows).drop_duplicates(['grid_id', 'scenario', 'cost_scenario', 'carbon_price_usd_t', 'mode'])
print(d.status.value_counts().to_dict(), len(d), 'max_residual', d.max_residual.max())
d.to_parquet(sys.argv[1], index=False)
