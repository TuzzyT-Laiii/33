"""第四章（碳价）重构图（2026-12-03）：main4-policy。模板选自 chutj 图库（编号见 ref/templates-sheet.png）。

4.1 a 量级对比（模板 3，Nature Plants Fig.5b 区间条）：2024 成本下碳价 0/100/200 时，不做柔性的供能成本、
      承接推理净收入（上限 50%）、柔性节省、承接推理后的柔性节省；灰条 P10–P90，深灰 P25–P75，色线为中位数，对数轴。
4.2 b 数字热力矩阵（模板 4，Nature Food Fig.3）：行为 2024 与六条风光储成本路径，列为四个指标 × 三档碳价，
      格内为全球中位数，颜色为相对 2024 同列的倍数。
    c 双变量地图：2024 年碳价 0→200 多省的钱 × 到 2035 年中性路径仍保留的比例（各网格取 11 类机群中位数），
      右侧纬度条为三种成本下多省的钱。
4.3 d 碳价响应曲线（模板 8b，Nature Food Fig.2b）：纵轴碳价、横轴柔性节省中位数，菱形为边际放大减半处；
    e 超过阈值的比例（模板 12，PNAS Fig.3C）：柔性节省高于实施成本的组合比例，线为 3 美元/MWh，带为 2–5；
    f 分区堆叠面积（模板 15，Nature Food Fig.3）：不做柔性时的购电排放 = 柔性后仍有的排放 + 柔性减掉的排放。
输入：results/sec4-policy-20261203/ 的 sec4-policy-pairs.parquet、sec4-policy-summary.csv（sec4_policy_compare.py）
与 sweep-pairs.parquet（sec4_policy_sweep.py，抽样细扫描）。
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from stable_limited_figs_common import DIV, ROOT, csv, draw_map, export, guides, latitude_strip, panel, setup

RES = ROOT / 'results/sec4-policy-20261203'
W = 180
TAU_COLORS = {0: '#E7BFA6', 100: '#D58A62', 200: '#9C3F22'}
PATHS = {'conservative': '#93CDB9', 'moderate': '#3F93A8', 'advanced': '#1B3F70'}
SWEEP_CASES = [('base-2024', '2024', 'black'), ('2030-moderate', '2030 moderate', '#8FC3CB'),
               ('2035-moderate', '2035 moderate', PATHS['moderate']), ('2035-advanced', '2035 advanced', PATHS['advanced'])]
ROWS = [('base-2024', '2024'), ('2030-conservative', '2030 Cons.'), ('2030-moderate', '2030 Mod.'),
        ('2030-advanced', '2030 Adv.'), ('2035-conservative', '2035 Cons.'), ('2035-moderate', '2035 Mod.'),
        ('2035-advanced', '2035 Adv.')]
EM_FLEX, EM_REST = '#2E8FA3', '#D9D9D9'
# 3×3 双变量色：行 = 2035 年保留比例（低→高），列 = 2024 年碳价杠杆（低→高）
BIV = [['#EDE6D6', '#E2B79A', '#C9774F'],
       ['#C6DDD5', '#B9A99B', '#9C5A44'],
       ['#8CC3C0', '#5E8E93', '#3B3F4F']]


class Canvas:
    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W / 25.4, h / 25.4))

    def rect(self, x, top, w, h):
        return [x / W, 1 - (top + h) / self.h, w / W, h / self.h]

    def ax(self, *a, **kw):
        return self.fig.add_axes(self.rect(*a), **kw)

    def letter(self, s, x, top):
        panel(self.fig, s, x / W, 1 - top / self.h)


def magnitude(cv, o):
    ax = cv.ax(13, 5, 50, 48)
    b = o[o.cost_scenario == 'base-2024']
    rows = [('S', 'Supply cost\nwithout\nflexibility'), ('N50', 'Net income\nfrom harvested\ninference'),
            ('V', 'Flexibility\nsaving'), ('V50', 'Flexibility\nsaving with\ninference')]
    out = []
    for i, (col, _) in enumerate(rows):
        for j, tau in enumerate(TAU_COLORS):
            x = b.loc[b.carbon_price_usd_t == tau, col].dropna()
            lo, q1, md, q3, hi = np.quantile(x, [.1, .25, .5, .75, .9])
            xc, w = i + (j - 1) * .27, .2
            ax.add_patch(Rectangle((xc - w / 2, lo), w, hi - lo, facecolor='#E3E3E3', edgecolor='none', zorder=2))
            ax.add_patch(Rectangle((xc - w / 2, q1), w, q3 - q1, facecolor='#B5B5B5', edgecolor='none', zorder=3))
            ax.plot([xc - w / 2 - .03, xc + w / 2 + .03], [md, md], color=TAU_COLORS[tau], lw=1.6, zorder=4,
                    solid_capstyle='butt')
            out.append(dict(quantity=col, carbon_price_usd_t=tau, n=len(x), p10=lo, p25=q1, median=md, p75=q3, p90=hi))
    ax.set_xticks(range(len(rows)), [r[1] for r in rows], fontsize=5.6)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-.55, len(rows) - .45)
    ax.set_yscale('log')
    ax.set_ylim(1, 1500)
    ax.set_ylabel('USD per MWh of data-centre electricity')
    guides(ax, 'y')
    ax.legend([Line2D([], [], color=c, lw=1.6) for c in TAU_COLORS.values()], [f'{t}' for t in TAU_COLORS],
              title='Carbon price (USD t$^{-1}$)', title_fontsize=5.6, loc='upper right', ncol=3, handlelength=1.1,
              columnspacing=.7, bbox_to_anchor=(1.02, 1.04))
    cv.letter('a', 1, 2)
    csv(pd.DataFrame(out), 'main4-policy-a')


def matrix(cv, s):
    ax = cv.ax(84, 14, 92, 37)
    metrics = [('S_med', 'Supply cost\n(USD MWh$^{-1}$)', '{:.0f}'), ('V_med', 'Flexibility saving\n(USD MWh$^{-1}$)', '{:.1f}'),
               ('V_over_N50_med', 'Saving / inference\nnet income (%)', '{:.1f}'),
               ('dEm_med', 'Emission reduction\n(kg CO$_2$ MWh$^{-1}$)', '{:.1f}')]
    taus = [0, 100, 200]
    vals = np.zeros((len(ROWS), len(metrics) * 3))
    rows = []
    for m, (col, _, _) in enumerate(metrics):
        piv = s.pivot(index='cost_scenario', columns='carbon', values=col)
        for t, tau in enumerate(taus):
            for r, (case, _) in enumerate(ROWS):
                vals[r, m * 3 + t] = piv.loc[case, tau]
                rows.append(dict(metric=col, cost_scenario=case, carbon_price_usd_t=tau, value=piv.loc[case, tau],
                                 ratio_to_2024=piv.loc[case, tau] / piv.loc['base-2024', tau]))
    ratio = vals / vals[0]
    norm = mpl.colors.TwoSlopeNorm(vmin=0, vcenter=1, vmax=1.4)
    ax.imshow(ratio, cmap=DIV, norm=norm, aspect='auto')
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            fmt = metrics[c // 3][2]
            dark = abs(norm(ratio[r, c]) - .5) > .33
            ax.text(c, r, fmt.format(vals[r, c]), ha='center', va='center', fontsize=5, color='white' if dark else '#222222')
    for x in [2.5, 5.5, 8.5]:
        ax.axvline(x, color='white', lw=2)
    for y in [0.5, 3.5]:
        ax.axhline(y, color='white', lw=2)
    ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS], fontsize=5.6)
    ax.set_xticks(range(12), [str(t) for t in taus] * 4, fontsize=5.2)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for sp in ax.spines.values():
        sp.set_visible(False)
    for m, (_, lab, _) in enumerate(metrics):
        ax.text(m * 3 + 1, -1.35, lab, ha='center', va='bottom', fontsize=5.6)
    ax.text(-.6, -.9, 'Carbon price', ha='right', va='center', fontsize=5.2)
    cax = cv.ax(140, 54, 30, 1.6)
    bar = cv.fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=cax, orientation='horizontal',
                          ticks=[0, .5, 1, 1.4])
    bar.outline.set_linewidth(.3)
    cax.tick_params(labelsize=5, length=1.5, pad=1)
    bar.set_label('Relative to 2024 at the same carbon price', fontsize=5.4, labelpad=1.5)
    cv.letter('b', 70, 2)
    csv(pd.DataFrame(rows), 'main4-policy-b')


def biv_map(cv, o):
    lever = {}
    for case in ['base-2024', '2035-moderate', '2035-advanced']:
        b = o[o.cost_scenario == case].pivot_table(index=['grid_id', 'scenario'], columns='carbon_price_usd_t', values='V')
        lever[case] = (b[200] - b[0]).groupby(level=0).median()
    lv = pd.DataFrame(lever)
    keep = lv['base-2024'] > .5
    x = lv['base-2024']
    y = (lv['2035-moderate'] / lv['base-2024']).where(keep)
    xb = np.array([4.5, 8.0])
    yb = np.array([.5, .75])
    xi = np.digitize(x, xb)
    yi = np.digitize(y.fillna(0), yb)
    colors = pd.Series([BIV[b][a] for a, b in zip(xi, yi)], index=lv.index)
    ax, _ = draw_map(cv.fig, cv.rect(2, 64, 104, 48), x, colors=colors)
    coords = pd.read_parquet(RES / 'grid-coords.parquet').set_index('grid_id')
    frames = [(lab, c, pd.DataFrame({'lat': coords.lat.reindex(lv.index), 'value': lv[case]}), case == 'base-2024')
              for case, lab, c in [('base-2024', '2024', 'black'), ('2035-moderate', '2035 Mod.', PATHS['moderate']),
                                   ('2035-advanced', '2035 Adv.', PATHS['advanced'])]]
    sax, strip = latitude_strip(cv.fig, ax, 13 / W, frames, 'Extra saving at\n200 vs 0 USD t$^{-1}$', xlim=(0, 10))
    sax.legend(loc='lower left', fontsize=4.6, handlelength=1, bbox_to_anchor=(-.1, 1.0), ncol=1, borderaxespad=0)
    kax = cv.ax(9, 93, 12, 12)
    for a in range(3):
        for b in range(3):
            kax.add_patch(Rectangle((a, b), 1, 1, facecolor=BIV[b][a], edgecolor='white', lw=.4))
    kax.set_xlim(0, 3)
    kax.set_ylim(0, 3)
    kax.set_xticks([1, 2], [f'{v:g}' for v in xb], fontsize=4.6)
    kax.set_yticks([1, 2], [f'{v:.0%}' for v in yb], fontsize=4.6)
    kax.tick_params(length=1, pad=1)
    kax.set_xlabel('2024 extra saving\n(USD MWh$^{-1}$)', fontsize=4.8, labelpad=1)
    kax.set_ylabel('Kept by 2035', fontsize=4.8, labelpad=1)
    for sp in kax.spines.values():
        sp.set_visible(False)
    cv.letter('c', 1, 61)
    out = lv.assign(retained_2035_moderate=y, x_class=xi, y_class=yi).reset_index()
    csv(out, 'main4-policy-c')
    csv(strip, 'main4-policy-c-latitude')


def response(cv, sw):
    ax = cv.ax(140, 64, 37, 46)
    rows = []
    for case, lab, c in SWEEP_CASES:
        g = sw[sw.cost_scenario == case]
        med = g.groupby('carbon_price_usd_t').V.median()
        q1 = g.groupby('carbon_price_usd_t').V.quantile(.25)
        q3 = g.groupby('carbon_price_usd_t').V.quantile(.75)
        t = med.index.to_numpy()
        ax.plot(med, t, color=c, lw=1, marker='o', ms=2.2, mec='white', mew=.3, zorder=3)
        slope = np.diff(med.to_numpy()) / np.diff(t)
        k = next((t[i] for i in range(1, len(slope)) if slope[i] <= slope[0] / 2), np.nan)
        if np.isfinite(k):
            ax.plot(med.loc[k], k, 'D', ms=4, color=c, mec='white', mew=.5, zorder=5)
        rows += [dict(cost_scenario=case, carbon_price_usd_t=tau, V_median=med.loc[tau], V_p25=q1.loc[tau],
                      V_p75=q3.loc[tau], half_slope_node=k) for tau in t]
    ax.set_ylim(0, 410)
    ax.set_yticks([0, 100, 200, 300, 400])
    ax.set_ylabel('Carbon price (USD t$^{-1}$)')
    ax.set_xlabel('Flexibility saving (USD MWh$^{-1}$)')
    guides(ax, 'both')
    ax.legend([Line2D([], [], color=c, lw=1) for _, _, c in SWEEP_CASES] + [Line2D([], [], marker='D', ls='', color='grey', ms=3)],
              [lab for _, lab, _ in SWEEP_CASES] + ['Marginal gain halved'], loc='lower right', fontsize=5, handlelength=1.5)
    cv.letter('d', 126, 61)
    csv(pd.DataFrame(rows), 'main4-policy-d')


def participation(cv, sw):
    ax = cv.ax(13, 132, 48, 38)
    rows = []
    for case, lab, c in SWEEP_CASES:
        g = sw[sw.cost_scenario == case].groupby('carbon_price_usd_t').V
        sh = {impl: g.apply(lambda x: (x >= impl).mean() * 100) for impl in (2, 3, 5)}
        t = sh[3].index.to_numpy()
        ax.plot(t, sh[3], color=c, lw=1, marker='o', ms=2, mec='white', mew=.3)
        ax.plot(t, sh[5], color=c, lw=.8, ls=(0, (3, 1.5)))
        rows += [dict(cost_scenario=case, carbon_price_usd_t=tau, share_ge2=sh[2].loc[tau], share_ge3=sh[3].loc[tau],
                      share_ge5=sh[5].loc[tau]) for tau in t]
    ax.set_xlim(0, 400)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel('Carbon price (USD t$^{-1}$)')
    ax.set_ylabel('Fleet–site pairs with saving above\nimplementation cost (%)')
    ax.set_ylim(top=100)
    guides(ax, 'y')
    ax.legend([Line2D([], [], color=c, lw=1) for _, _, c in SWEEP_CASES]
              + [Line2D([], [], color='grey', lw=1), Line2D([], [], color='grey', lw=.8, ls=(0, (3, 1.5)))],
              [lab for _, lab, _ in SWEEP_CASES] + ['3 USD MWh$^{-1}$', '5 USD MWh$^{-1}$'],
              loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=4.8, handlelength=1.8, ncol=3, columnspacing=.8, borderaxespad=.2)
    cv.letter('e', 1, 123)
    csv(pd.DataFrame(rows), 'main4-policy-e')


def emissions(cv, sw):
    rows = []
    for k, (case, lab, c) in enumerate(SWEEP_CASES):
        ax = cv.ax(76 + k * 26, 126, 23, 44)
        g = sw[sw.cost_scenario == case].groupby('carbon_price_usd_t')
        base, red = g.Em_seq.median(), g.dEm.median()
        t = base.index.to_numpy()
        ax.fill_between(t, 0, base - red, color=EM_REST, lw=0)
        ax.fill_between(t, base - red, base, color=EM_FLEX, lw=0)
        ax.plot(t, base, color='black', lw=.8)
        ax.set_xlim(0, 400)
        ax.set_ylim(0, 200)
        ax.set_xticks([0, 100, 200, 300, 400], ['0', '', '200', '', '400'])
        ax.text(.95, .95, lab, transform=ax.transAxes, ha='right', va='top', fontsize=5.4, color=c if c != 'black' else '#222222')
        if k == 0:
            ax.set_ylabel('Purchased-electricity emissions\n(kg CO$_2$ MWh$^{-1}$)')
        else:
            ax.set_yticklabels([])
        if k == 1:
            ax.set_xlabel('Carbon price (USD t$^{-1}$)', x=1.1)
        guides(ax, 'y')
        rows += [dict(cost_scenario=case, carbon_price_usd_t=tau, emissions_without_flex=base.loc[tau],
                      reduced_by_flex=red.loc[tau]) for tau in t]
    cv.fig.legend([Patch(color=EM_REST), Patch(color=EM_FLEX)], ['Remaining with flexibility', 'Reduced by flexibility'],
                  loc='upper right', bbox_to_anchor=(.99, 1 - 120.5 / cv.h), ncol=2, fontsize=5.2, handlelength=1)
    cv.letter('f', 64, 123)
    csv(pd.DataFrame(rows), 'main4-policy-f')


def marginal(cv, sw):
    """d：碳价每涨 100 美元/吨柔性节省多涨多少（逐对差分的中位数）；
    色带为边际效果不低于 2024 年起始值一半（统一的绝对门槛）的碳价区间，虚线为该门槛。"""
    ax = cv.ax(140, 64, 37, 46)
    rows, curves = [], {}
    for case, lab, c in SWEEP_CASES:
        piv = sw[sw.cost_scenario == case].pivot_table(index=['grid_id', 'scenario'], columns='carbon_price_usd_t', values='V')
        t = piv.columns.to_numpy()
        curves[case] = (t, pd.Series([((piv[b] - piv[a]) / (b - a) * 100).median() for a, b in zip(t[:-1], t[1:])],
                                     index=(t[:-1] + t[1:]) / 2))
    thr = curves['base-2024'][1].iloc[0] / 2
    for k, (case, lab, c) in enumerate(SWEEP_CASES):
        t, m = curves[case]
        ax.plot(m.index, m, color=c, lw=1, marker='o', ms=2.2, mec='white', mew=.3, zorder=3)
        ok = m.to_numpy() >= thr
        # 有效区间：从 0 起连续满足门槛的各段
        n = len(ok) if ok.all() else int(np.argmin(ok))
        hi = t[n] if n else np.nan
        y = -.35 - k * .32
        if n:
            ax.plot([0, hi], [y, y], color=c, lw=2.6, solid_capstyle='butt', clip_on=False)
        else:
            ax.plot([0], [y], marker='|', ms=4, color=c, clip_on=False)
        rows += [dict(cost_scenario=case, carbon_mid=x, marginal_per100=v, threshold=thr, effective_high=hi)
                 for x, v in m.items()]
    ax.axhline(thr, color='#777777', lw=.6, ls=(0, (3, 2)))
    ax.axhline(0, color='#999999', lw=.5)
    ax.set_xlim(0, 400)
    ax.set_ylim(-1.7, None)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel('Carbon price (USD t$^{-1}$)')
    ax.set_ylabel('Extra saving per 100 USD t$^{-1}$\n(USD MWh$^{-1}$)')
    guides(ax, 'y')
    ax.legend([Line2D([], [], color=c, lw=1) for _, _, c in SWEEP_CASES], [lab for _, lab, _ in SWEEP_CASES],
              loc='upper right', fontsize=5, handlelength=1.5)
    cv.letter('d', 126, 61)
    csv(pd.DataFrame(rows), 'main4-policy-d-marginal')


def main():
    import sys
    style = sys.argv[1] if len(sys.argv) > 1 else 'response'
    setup()
    o = pd.read_parquet(RES / 'sec4-policy-pairs.parquet')
    s = pd.read_csv(RES / 'sec4-policy-summary.csv')
    cv = Canvas(182)
    magnitude(cv, o)
    matrix(cv, s)
    biv_map(cv, o)
    sw_path = RES / 'sweep-pairs.parquet'
    if sw_path.exists():
        sw = pd.read_parquet(sw_path)
        (marginal if style == 'marginal' else response)(cv, sw)
        participation(cv, sw)
        emissions(cv, sw)
    export(cv.fig, 'main4-policy' if style == 'response' else 'main4-policy-marginal')


if __name__ == '__main__':
    main()
