"""图 2（结果稿 v46）新增面板 d 的输入：相同承接量（推理占平均闲置 0.1、0.2）下节省、减排、接入容量削减的保留率。

口径同 meeting-restructure-20261120/common_abs.py：逐对比值取中位数（减排只取不接推理时减排 > 1 kg/MWh 的对，
接入容量只取削减 > 0.5% 的对），再在各情境四档强度对应的承接量之间线性插值；承接上限不到该承接量的情境不插值。
用法：python analysis/prepare_fig2_v46.py D:/codex-runs
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else 'D:/codex-runs')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/fig2-v46-20261130'
OUT.mkdir(parents=True, exist_ok=True)

mx = pd.read_csv(ROOT / 'results/residual-flex-global-20261115/max-intensity.csv').set_index('scenario').max_intensity
p = pd.read_parquet(SRC / 'meeting-restructure-20261120/out/paired-full.parquet',
                    columns=['grid_id', 'scenario', 'intensity_of_max', 'V', 'dEm', 'dCap_pct'])
b = p[p.intensity_of_max.eq(0)].set_index(['grid_id', 'scenario'])
rows = []
for (s, I), sub in p.groupby(['scenario', 'intensity_of_max']):
    bb = b.reindex(pd.MultiIndex.from_arrays([sub.grid_id, sub.scenario]))
    rows.append(dict(scenario=s, absorbed=I * mx[s],
                     saving=np.median(sub.V.to_numpy() / bb.V.to_numpy()),
                     emission=np.nanmedian(np.where(bb.dEm.to_numpy() > 1e-3, sub.dEm.to_numpy() / bb.dEm.to_numpy(), np.nan)),
                     capacity=np.nanmedian(np.where(bb.dCap_pct.to_numpy() > .5,
                                                    sub.dCap_pct.to_numpy() / bb.dCap_pct.to_numpy(), np.nan))))
r = pd.DataFrame(rows)
r.to_csv(OUT / 'retention-by-intensity.csv', index=False, encoding='utf-8-sig')
out = []
for s, sub in r.groupby('scenario'):
    sub = sub.sort_values('absorbed')
    for a in (.1, .2):
        if sub.absorbed.max() + 1e-9 >= a:
            out.append(dict(scenario=s, absorbed=a, **{k: np.interp(a, sub.absorbed, sub[k])
                                                       for k in ('saving', 'emission', 'capacity')}))
o = pd.DataFrame(out)
o.to_csv(OUT / 'retention-equal-absorption.csv', index=False, encoding='utf-8-sig')
print(o.round(3).to_string())
