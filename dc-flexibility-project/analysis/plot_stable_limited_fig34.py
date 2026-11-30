"""结果稿 v47 起原图 3 拆为两张：主文图 3（技术降本，第三章 3.1–3.4）与主文图 4（碳价，第四章 4.1–4.3）。

主文图 3（main3-learning）：
  3.1 a 2035 乐观路径柔性节省相对 2024 的倍数地图；b 三条路径的轨迹（倍数 × 占供能成本）；
      c 不做柔性时储能时长 vs 节省倍数；d 各路径下省钱方式（毛节省构成）与占供能成本；
  3.2 e 各路径购电排放基准与柔性减排（比例基本不变）；
  3.3 f 2035 年三条卡价路径下规划阶段减配节省与现状柔性；
  3.4 g 允许增减卡时减卡比例随推理强度的变化（只许加卡时无一加卡，见图注）。
主文图 4（main4-carbon）：
  4.1 a 碳价 200 比 0 多省的钱地图；b 全球与六大洲多省的钱与减排减少；c 碳价 0/100/200 下省钱方式与占供能成本；
  4.2 d 各用途节省下十分位从碳价 0 到 200；
  4.3 e 各供能成本情景下的供能成本与碳价放大倍数。
面板绘制沿用 plot_stable_limited_fig4.py（原图 3 的脚本）；e、f 的输入见 results/fig34-v47-20261130。
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_stable_limited_fig4 import (COMPS, DECOMP, DIV, LEVELS, PATHS, REGIONS, SEC4, SUPP, TEAL, TERRA, USES,
                                      marginal_map, prepare)
from stable_limited_figs_common import (COLORS, DARK, GROUP, NOTE, ROOT, SCENARIOS, SEQ, csv, export, guides, paired, panel,
                                        setup, use)

V47 = ROOT / 'results/fig34-v47-20261130'
W = 180
EM_COLOR = '#17646C'
PATH_LABEL = {'conservative': 'Cons.', 'moderate': 'Mod.', 'advanced': 'Adv.'}


class Canvas:
    """按 mm 定位（左、上、宽、高）。"""

    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W / 25.4, h / 25.4))

    def rect(self, x, top, w, h):
        return [x / W, 1 - (top + h) / self.h, w / W, h / self.h]

    def ax(self, *a, **kw):
        return self.fig.add_axes(self.rect(*a), **kw)

    def letter(self, s, x, top):
        panel(self.fig, s, x / W, 1 - top / self.h)


def composition(cv, cases, bar_box, pct_box, label_net=True):
    """毛节省构成（四项占比，条内标市电电费与储能占比，右侧为净节省）+ 各用途节省占供能成本的比例。"""
    y = np.arange(len(cases))[::-1].astype(float)
    ax1, axs = cv.ax(*bar_box), cv.ax(*pct_box)
    rows = []
    for yi, (name, a, u) in zip(y, cases):
        v = {k: max(a[f'{k}_saving_mean_usd_mwh'], 0) for k, _, _ in COMPS}
        gross = sum(v.values())
        left = 0
        for k, lab, col in COMPS:
            w = v[k] / gross * 100
            ax1.barh(yi, w, left=left, height=.62, color=col, lw=0, zorder=2)
            if k in ('grid_energy', 'storage') and w >= 9:
                ax1.text(left + w / 2, yi, f'{w:.0f}%', ha='center', va='center', fontsize=5.4, fontweight='bold',
                         color='white' if k == 'grid_energy' else '#2B2B2B', zorder=3)
            left += w
            rows.append({'case': name, 'component': k, 'share_of_gross_pct': w, 'usd_mwh': v[k]})
        if label_net:
            ax1.text(101.5, yi, f'{a.saving_mean_usd_mwh:.1f}', ha='left', va='center', fontsize=5.4,
                     fontweight='bold', color='#2B2B2B')
        for _, r in u.iterrows():
            axs.scatter(r.saving_share_of_supply_cost_median_pct, yi, s=11, color=COLORS[r.use], edgecolors='white',
                        lw=.4, zorder=3)
            rows.append({'case': name, 'component': 'pct_' + r.use,
                         'share_of_supply_cost_median_pct': r.saving_share_of_supply_cost_median_pct})
        sup = u.saving_share_of_supply_cost_median_pct
        axs.text(sup.max() + .5, yi, f'{sup.min():.1f}–{sup.max():.1f}%', ha='left', va='center', fontsize=5,
                 color='#2B2B2B')
    ax1.set_yticks(y, [c[0] for c in cases], fontsize=5.6)
    ax1.tick_params(axis='y', length=0)
    ax1.spines['left'].set_visible(False)
    ax1.set_xlim(0, 100)
    ax1.set_xticks([0, 50, 100])
    ax1.set_xlabel('Share of gross saving (%)', fontsize=6, labelpad=1)
    if label_net:
        ax1.text(101.5, y[0] + .45, 'Net', ha='left', va='bottom', fontsize=4.8, fontweight='bold')
    ax1.legend(handles=[Patch(color=col, label=lab) for _, lab, col in COMPS], loc='lower left',
               bbox_to_anchor=(-.02, 1.0), ncol=2, fontsize=4.8, handlelength=.9, columnspacing=.8,
               borderaxespad=.2, labelspacing=.3)
    for ax in (ax1, axs):
        ax.set_ylim(-.6, len(cases) - .4)
    axs.set_yticks([])
    axs.spines['left'].set_visible(False)
    axs.set_xlim(0, 22)
    axs.set_xticks([0, 10, 20])
    axs.set_xlabel('% of supply cost', fontsize=6, labelpad=1)
    guides(axs)
    return pd.DataFrame(rows)


def use_legend(ax, **kw):
    ax.legend(handles=[Line2D([], [], marker='o', ls='none', color=COLORS[u], ms=3, label=GROUP[u]) for u in USES],
              fontsize=4.8, handletextpad=.1, columnspacing=.5, borderaxespad=.2, **kw)


# ======================================================================== 主文图 3：技术降本
def learning_figure(lg):
    cv = Canvas(190)
    fig = cv.fig
    out = {}
    # ---- a 2035 乐观路径的节省倍数地图（版式同碳价图 a，柱以 1 为基线）
    w = lg.pivot_table(index=['grid_id', 'scenario'], columns='cost_scenario', values='Vmwh')
    ratio = w.div(w['base-2024'], axis=0)
    rmap = ratio['2035-advanced'].groupby(level=0).median()
    bounds = np.array([.4, .5, .6, .7, .8, .9, 1.0, 1.1, 1.2])
    cmap = mpl.colors.ListedColormap(list(DIV(np.linspace(0, .42, 6))) + list(DIV(np.linspace(.66, .95, 2))))
    cmap.set_over(DIV(1.0))
    cmap.set_under(DIV(0.))
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
    marginal_map(fig, cv.rect(12, 16, 92, 42), rmap, cmap, norm, (.5, 1.2), [.6, .8, 1.0, 1.2], '× 2024', '× 2024',
                 base=1., hist_ticks=[.4, .8, 1.2], med_fmt='{:.2f}', top_h=.045, side_w=.075)
    cv.letter('a', 2, 3)

    # ---- b 三条路径的轨迹
    lr = pd.read_csv(SUPP / 'learning-ratio-all.csv')
    lr = lr[lr.intensity_of_max.eq(0)].set_index(['cost_scenario', 'carbon_price_usd_t']).ratio_median
    pct = pd.read_csv(SEC4 / 'learning-pct-all.csv')
    pct0 = pct[pct.intensity_of_max.eq(0)].set_index('cost_scenario')
    axb = cv.ax(134, 10, 42, 46)
    rows_b = []
    for path, pc in PATHS.items():
        cs_ = ['base-2024', f'2030-{path}', f'2035-{path}']
        xs = [1.0] + [lr[(c, 100.)] for c in cs_[1:]]
        lo = [1.0] + [min(lr[(c, 0.)], lr[(c, 200.)]) for c in cs_[1:]]
        hi = [1.0] + [max(lr[(c, 0.)], lr[(c, 200.)]) for c in cs_[1:]]
        ys_ = [pct0.loc[c, 'pct_median'] for c in cs_]
        for k in range(2):
            axb.annotate('', xy=(xs[k + 1], ys_[k + 1]), xytext=(xs[k], ys_[k]),
                         arrowprops=dict(arrowstyle='-|>', color=pc, lw=1.1, mutation_scale=6, shrinkA=2.5, shrinkB=2.5))
        axb.errorbar(xs[1:], ys_[1:], xerr=[np.subtract(xs, lo)[1:], np.subtract(hi, xs)[1:]], fmt='none', ecolor=pc,
                     elinewidth=.6, capsize=1.2, alpha=.8)
        axb.scatter(xs[1:], ys_[1:], s=[14, 22], color=pc, edgecolors='white', lw=.5, zorder=3)
        dx, dy, ha = {'advanced': (0, .3, 'center'), 'moderate': (0, .3, 'center'),
                      'conservative': (.025, 0, 'left')}[path]
        axb.text(xs[-1] + dx, ys_[-1] + dy, f'{path.capitalize()}{chr(10) if path == "conservative" else " "}2035',
                 fontsize=4.8, color=pc, ha=ha, linespacing=1.05, va='bottom' if dy > 0 else 'center', fontweight='bold')
        rows_b.append(pd.DataFrame({'path': path, 'cost_scenario': cs_, 'ratio_c100': xs, 'ratio_low': lo,
                                    'ratio_high': hi, 'pct_of_supply': ys_}))
    axb.scatter(1, pct0.loc['base-2024', 'pct_median'], marker='*', s=40, color='black', edgecolors='white', lw=.4,
                zorder=4)
    axb.text(1.01, pct0.loc['base-2024', 'pct_median'] - .25, '2024', fontsize=4.8, ha='left', va='top')
    axb.axvline(1, color='#9A9A9A', lw=.5, zorder=0)
    axb.set_xlim(.55, 1.2)
    axb.set_ylim(8, 12)
    axb.tick_params(labelsize=5.2)
    axb.set_xlabel('Flexibility saving (× 2024)', fontsize=6, labelpad=1)
    axb.set_ylabel('Saving (% of supply cost)', fontsize=6, labelpad=1)
    guides(axb, 'both')
    cv.letter('b', 124, 3)

    # ---- c 储能时长 vs 节省倍数
    lg = lg.copy()
    lg['store_h'] = lg.batt_seq / (lg.E0 / 8760)
    brat = lg.pivot_table(index=['grid_id', 'scenario'], columns='cost_scenario', values='store_h')
    paths6 = [c for c in ratio.columns if c != 'base-2024']
    xs, ys = brat[paths6].to_numpy().ravel(), ratio[paths6].to_numpy().ravel()
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    axc = cv.ax(14, 80, 52, 38)
    hh = axc.hist2d(xs, ys, bins=[np.linspace(0, 16, 33), np.linspace(0, 1.6, 33)], cmap=SEQ,
                    norm=mpl.colors.LogNorm(1, 3e4), cmin=1, rasterized=True)
    edges = np.linspace(0, 16, 17)
    mid = (edges[:-1] + edges[1:]) / 2
    gb = pd.Series(ys).groupby(pd.cut(xs, edges), observed=False)
    okm = gb.size().to_numpy() >= 200
    axc.plot(mid[okm], gb.median().to_numpy()[okm], color='black', lw=1.3, zorder=3)
    axc.axhline(1, color='#9A9A9A', lw=.5, zorder=2)
    rows_c = []
    for cs_ in paths6:
        yr, path = cs_.split('-')
        bx, by = brat[cs_].median(), ratio[cs_].median()
        axc.scatter(bx, by, marker='o' if yr == '2030' else '^', s=18, color=PATHS[path], edgecolors='white', lw=.5,
                    zorder=4)
        rows_c.append({'cost_scenario': cs_, 'storage_hours_median': bx, 'saving_ratio_median': by})
    axc.set_xlim(0, 16)
    axc.set_ylim(0, 1.6)
    axc.tick_params(labelsize=5.2)
    axc.set_xlabel('Storage without flexibility (h)', fontsize=6, labelpad=1)
    axc.set_ylabel('Flexibility saving (× 2024)', fontsize=6, labelpad=1)
    axc.legend(handles=[Line2D([], [], marker='o', ls='none', color='#777777', markersize=3, label='2030 path median'),
                        Line2D([], [], marker='^', ls='none', color='#777777', markersize=3.2, label='2035 path median'),
                        Line2D([], [], color='black', lw=1.3, label='Binned median')],
                loc='lower left', fontsize=4.6, handletextpad=.3, labelspacing=.25, borderaxespad=.3, frameon=True,
                framealpha=.85, edgecolor='none')
    cax = cv.ax(67.5, 80, 1.2, 38)
    cb = fig.colorbar(hh[3], cax=cax)
    cb.ax.tick_params(labelsize=4.6, length=1.5, pad=1)
    cb.set_label('Cases', fontsize=5.2, labelpad=1)
    cv.letter('c', 2, 75)

    # ---- d 省钱方式：2024 与六条路径（碳价 100、不接推理）
    ca = pd.read_csv(DECOMP / 'sec4-carbon-all.csv')
    ca = ca[ca.intensity_of_max.eq(0)].set_index('carbon_price_usd_t')
    cu = pd.read_csv(DECOMP / 'sec4-carbon-by-use.csv')
    cu = cu[cu.intensity_of_max.eq(0)]
    la = pd.read_csv(DECOMP / 'sec4-learning-all.csv')
    la = la[la.intensity_of_max.eq(0)].set_index('cost_scenario')
    lu = pd.read_csv(DECOMP / 'sec4-learning-by-use.csv')
    lu = lu[lu.intensity_of_max.eq(0)]
    cases = [('2024', ca.loc[100], cu[cu.carbon_price_usd_t.eq(100)])]
    for yr in (2030, 2035):
        for path in ('conservative', 'moderate', 'advanced'):
            k = f'{yr}-{path}'
            cases.append((f'{yr} {path}', la.loc[k], lu[lu.cost_scenario.eq(k)]))
    rows_d = composition(cv, cases, (104, 80, 40, 38), (154, 80, 16, 38))
    cv.letter('d', 80, 75)

    # ---- e 3.2 购电排放基准与柔性减排（kg CO2/MWh），条上为减排比例
    em = pd.read_csv(V47 / 'path-emissions.csv', encoding='utf-8-sig').set_index('cost_scenario')
    order = ['2024', '2030-conservative', '2030-moderate', '2030-advanced', '2035-conservative', '2035-moderate',
             '2035-advanced']
    xpos = np.array([0, 1.4, 2.4, 3.4, 4.8, 5.8, 6.8])
    axe = cv.ax(14, 140, 56, 34)
    for x, cs_ in zip(xpos, order):
        r = em.loc[cs_]
        edge = 'black' if cs_ == '2024' else PATHS[cs_.split('-')[1]]
        axe.bar(x, r.base_em_kg, width=.72, color='#E4E4E4', edgecolor=edge, lw=.5, zorder=2)
        axe.bar(x, r.dEm_kg, width=.72, color=EM_COLOR, lw=0, zorder=3)
        axe.text(x, r.dEm_kg + 2, f'{r.dEm_kg:.1f}', ha='center', va='bottom', fontsize=4.8, color=EM_COLOR,
                 fontweight='bold', zorder=4)
        axe.text(x, r.base_em_kg + 3, f'{r.dEm_pct:.0f}%', ha='center', va='bottom', fontsize=4.8, color=DARK)
    axe.set_xticks(xpos, ['2024'] + [PATH_LABEL[c.split('-')[1]] for c in order[1:]], fontsize=5)
    for x, yr in ((2.4, '2030'), (5.8, '2035')):
        axe.text(x, -20, yr, ha='center', va='top', fontsize=5.4, fontweight='bold')
    axe.tick_params(axis='x', length=0, pad=1.5)
    axe.set_xlim(-.6, 7.4)
    axe.set_ylim(0, 165)
    axe.set_yticks([0, 50, 100, 150])
    axe.tick_params(axis='y', labelsize=5.2)
    axe.set_ylabel('kg CO$_2$ per MWh', fontsize=6, labelpad=1)
    guides(axe, 'y')
    axe.legend(handles=[Patch(facecolor='#E4E4E4', edgecolor='#777777', lw=.5, label='Purchase emissions, no flexibility'),
                        Patch(color=EM_COLOR, label='Cut by flexibility (% above bar)')],
               loc='upper right', fontsize=4.8, handlelength=1, borderaxespad=.2)
    cv.letter('e', 2, 135)

    # ---- f 3.3 卡价路径下的减配节省（对数轴）：每个用途一列点（11 类机群），空心为同一路径下的现状柔性
    cp = pd.read_csv(V47 / 'card-path-downsizing.csv', encoding='utf-8-sig')
    cases_f = [('2024', '2024\n1×', 'black'), ('2035-advanced', 'Adv.\n0.22×', PATHS['advanced']),
               ('2035-moderate', 'Mod.\n0.60×', PATHS['moderate']), ('2035-conservative', 'Cons.\n1.92×', PATHS['conservative'])]
    axf = cv.ax(84, 140, 40, 34)
    off = {u: (i - 2) * .1 for i, u in enumerate(USES)}
    for k, (cs_, lab, col) in enumerate(cases_f):
        sub = cp[cp.case.eq(cs_)]
        for _, r in sub.iterrows():
            u = use(r.scenario)
            axf.scatter(k + off[u], r.downsizing, marker='s', s=9, color=COLORS[u], lw=0, zorder=3)
            axf.scatter(k + off[u], r.flexibility, marker='o', s=8, facecolors='white', edgecolors=COLORS[u], lw=.6,
                        zorder=3)
        axf.text(k, sub.downsizing.max() * 1.5, f'×{sub.ratio.min():.0f}–{sub.ratio.max():.0f}', ha='center',
                 va='bottom', fontsize=4.8, color=col, fontweight='bold')
    axf.set_yscale('log')
    axf.set_ylim(1, 5000)
    axf.set_yticks([1, 10, 100, 1000], ['1', '10', '100', '1,000'])
    axf.minorticks_off()
    axf.set_xticks(range(len(cases_f)), [c[1] for c in cases_f], fontsize=5)
    axf.tick_params(axis='x', length=0, pad=1.5)
    axf.tick_params(axis='y', labelsize=5.2)
    axf.set_xlim(-.5, 3.5)
    axf.set_ylabel('USD per MWh (log scale)', fontsize=6, labelpad=1)
    guides(axf, 'y')
    axf.legend(handles=[Line2D([], [], marker='s', ls='none', color='#777777', ms=3, label='Downsizing'),
                        Line2D([], [], marker='o', ls='none', mfc='white', mec='#777777', ms=3, label='Current flexibility')],
               loc='lower center', ncol=2, fontsize=4.6, handletextpad=.2, borderaxespad=.2, columnspacing=.8)
    cv.letter('f', 74, 135)

    # ---- g 3.4 允许增减卡时的减卡比例随推理强度
    cut = pd.read_csv(SUPP / 'card-city/free-cut-share.csv')
    cs = cut.groupby(['scenario', 'intensity_of_max']).cut_share_median.median().unstack() * 100
    axg = cv.ax(142, 140, 30, 34)
    xx = np.array(LEVELS) * 100
    rows_g = []
    for u in USES:
        sub = cs.loc[[s for s in SCENARIOS if use(s) == u], LEVELS]
        lo, md, hi = sub.min().to_numpy(), sub.median().to_numpy(), sub.max().to_numpy()
        if len(sub) > 1:
            axg.fill_between(xx, lo, hi, color=COLORS[u], alpha=.18, lw=0)
        axg.plot(xx, md, color=COLORS[u], lw=1.2, marker='o', ms=2.6, mec='white', mew=.4)
        axg.text(-3, md[0] + {'HPC': -1.2, 'SAI': 1.0}.get(u, 0), GROUP[u], color=COLORS[u], fontsize=4.8,
                 fontweight='bold', ha='right', va='center')
        rows_g.append(pd.DataFrame({'use': u, 'intensity_of_cap': LEVELS, 'cut_share_min_pct': lo,
                                    'cut_share_median_pct': md, 'cut_share_max_pct': hi}))
    axg.set_xlim(-2, 77)
    axg.set_ylim(0, 35)
    axg.set_xticks(xx)
    axg.set_yticks([0, 10, 20, 30])
    axg.tick_params(labelsize=5.2)
    axg.yaxis.tick_right()
    axg.yaxis.set_label_position('right')
    axg.spines['left'].set_visible(False)
    axg.spines['right'].set_visible(True)
    axg.set_xlabel('Inference (% of cap)', fontsize=6, labelpad=1)
    axg.set_ylabel('Cards cut (% of fleet)', fontsize=6, labelpad=2)
    guides(axg, 'y')
    cv.letter('g', 128, 135)

    export(fig, 'main3-learning')
    csv(pd.DataFrame({'grid_id': rmap.index, 'saving_ratio_2035_advanced': rmap.values}), 'main3a')
    csv(pd.concat(rows_b), 'main3b')
    csv(pd.DataFrame(rows_c), 'main3c')
    csv(rows_d, 'main3d')
    csv(em.reset_index(), 'main3e')
    csv(cp, 'main3f')
    csv(pd.concat(rows_g), 'main3g')
    out['a'] = rmap.describe()
    return out


# ======================================================================== 主文图 4：碳价
def carbon_figure(cg):
    cv = Canvas(160)
    fig = cv.fig
    cont = paired().drop_duplicates('grid_id').set_index('grid_id').continent
    z0 = cg[cg.intensity_of_max.eq(0)]
    wv = z0.pivot_table(index=['grid_id', 'scenario'], columns='carbon_price_usd_t', values='V')
    we = z0.pivot_table(index=['grid_id', 'scenario'], columns='carbon_price_usd_t', values='dEm') * 1000
    dv = (wv[200] - wv[0]).groupby(level=0).median()
    bounds = np.arange(0, 12.01, 1.5)
    cmap = mpl.colors.ListedColormap(SEQ(np.linspace(0, 1, len(bounds) - 1)))
    cmap.set_over(SEQ(1.0))
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
    marginal_map(fig, cv.rect(12, 14, 124, 52), dv, cmap, norm, (0, 12), [0, 6, 12], 'USD/MWh',
                 'Extra saving at 200 USD/t (USD/MWh)', hist_ticks=range(0, 13, 3), top_h=.05, side_w=.11)
    cv.letter('a', 2, 3)

    # ---- b 全球与六大洲：右为多省的钱，左为柔性减排的减少
    pair = pd.DataFrame({'dv': dv, 'de': (we[200] - we[0]).groupby(level=0).median()})
    pair['region'] = pair.index.map(cont)
    rows = [('Global', pair)] + [(r, pair[pair.region.eq(r)]) for r in REGIONS]
    ys = np.arange(len(rows))[::-1]
    axl, axr = cv.ax(24, 80, 30, 30), cv.ax(55, 80, 30, 30)
    tab_b = []
    for y, (name, g) in zip(ys, rows):
        v, e = g.dv.median(), g.de.median()
        tab_b.append({'region': name, 'extra_saving_usd_mwh': v, 'emission_cut_change_kg_mwh': e, 'grids': len(g)})
        axr.barh(y, v, height=.62, color=TEAL, lw=0)
        axl.barh(y, -e, height=.62, color=TERRA, lw=0)
        axr.text(v + .3, y, f'+{v:.1f}', fontsize=4.8, va='center', ha='left', color=TEAL)
        axl.text(-e + .6, y, f'{e:.1f}', fontsize=4.8, va='center', ha='right', color=TERRA)
    axl.set_xlim(32, 0)
    axr.set_xlim(0, 12)
    axl.set_xticks([30, 20, 10])
    axr.set_xticks([0, 4, 8, 12])
    axl.set_yticks(ys, [n for n, _ in rows], fontsize=5.2)
    axl.get_yticklabels()[0].set_fontweight('bold')
    axl.tick_params(axis='y', length=0, pad=2)
    axr.set_yticks([])
    for ax in (axl, axr):
        ax.set_ylim(-.6, len(rows) - .4)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='x', labelsize=5.2)
        guides(ax, 'x')
    axr.axvline(0, color=DARK, lw=.6)
    axl.set_xlabel('Emission cut lost (kg CO$_2$/MWh)', fontsize=5.6, labelpad=1, color=TERRA)
    axr.set_xlabel('Extra saving (USD/MWh)', fontsize=5.6, labelpad=1, color=TEAL)
    cv.letter('b', 2, 76)

    # ---- c 碳价 0/100/200 下的省钱方式
    ca = pd.read_csv(DECOMP / 'sec4-carbon-all.csv')
    ca = ca[ca.intensity_of_max.eq(0)].set_index('carbon_price_usd_t')
    cu = pd.read_csv(DECOMP / 'sec4-carbon-by-use.csv')
    cu = cu[cu.intensity_of_max.eq(0)]
    cases = [(f'Carbon {c} USD/t', ca.loc[c], cu[cu.carbon_price_usd_t.eq(c)]) for c in (0, 100, 200)]
    rows_c = composition(cv, cases, (118, 88, 34, 20), (160, 88, 16, 20))
    cv.letter('c', 94, 76)

    # ---- d 4.2 各用途节省下十分位：碳价 0（空心）→ 200（实心），浅为不接推理、深为推理 75%
    axd = cv.ax(22, 124, 62, 26)
    rows_d, yl = [], []
    groups = ['All'] + USES
    for k, u in enumerate(groups):
        for off, lv, alpha in ((.17, 0, .45), (-.17, .75, 1)):
            g = cg[cg.intensity_of_max.eq(lv)] if u == 'All' else cg[cg.intensity_of_max.eq(lv) & cg.use.eq(u)]
            p10 = g.groupby('carbon_price_usd_t').V.quantile(.1)
            y = len(groups) - 1 - k + off
            colr = 'black' if u == 'All' else COLORS[u]
            axd.plot([p10[0], p10[200]], [y, y], color=colr, lw=1.5, alpha=alpha, solid_capstyle='butt')
            axd.scatter(p10[0], y, s=11, facecolor='white', edgecolor=colr, lw=.7, zorder=3)
            axd.scatter(p10[200], y, s=13, color=colr, edgecolor='white', lw=.4, zorder=3, alpha=max(alpha, .6))
            axd.text(p10[200] + .12, y, f'×{p10[200] / p10[0]:.2f}', fontsize=4.4, va='center', ha='left',
                     color=colr, alpha=max(alpha, .7))
            rows_d.append({'group': u, 'intensity_of_cap': lv, 'p10_c0': p10[0], 'p10_c100': p10[100],
                           'p10_c200': p10[200]})
        yl.append(len(groups) - 1 - k)
    axd.set_yticks(yl, ['All fleets'] + [GROUP[u] for u in USES], fontsize=5.2)
    for t, u in zip(axd.get_yticklabels(), groups):
        t.set_color('black' if u == 'All' else COLORS[u])
        t.set_fontweight('bold' if u == 'All' else 'normal')
    axd.tick_params(axis='y', length=0, pad=2)
    axd.spines['left'].set_visible(False)
    axd.set_xlim(0, 12.5)
    axd.set_ylim(-.6, len(groups) - .4)
    axd.tick_params(axis='x', labelsize=5.2)
    axd.set_xlabel('Lower decile of saving (USD/MWh)', fontsize=6, labelpad=1)
    guides(axd, 'x')
    axd.legend(handles=[Line2D([], [], marker='o', ls='none', mfc='white', mec=DARK, ms=3, label='0 USD/t'),
                        Line2D([], [], marker='o', ls='none', color=DARK, ms=3, label='200 USD/t'),
                        Line2D([], [], color=DARK, lw=1.5, alpha=.45, label='No inference'),
                        Line2D([], [], color=DARK, lw=1.5, label='75% of cap')],
               loc='lower right', fontsize=4.6, ncol=2, handlelength=1.1, columnspacing=.6, labelspacing=.25,
               borderaxespad=.2, frameon=True, framealpha=.9, edgecolor='none')
    cv.letter('d', 2, 119)

    # ---- e 4.3 供能成本 vs 碳价放大倍数（气泡大小为单调上升比例）
    pct = pd.read_csv(SEC4 / 'learning-pct-all.csv')
    pct0 = pct[pct.intensity_of_max.eq(0)]
    am = pd.read_csv(SUPP / 'carbon-amplification-all.csv')
    am = am[am.intensity_of_max.eq(0)].merge(pct0, on='cost_scenario')
    axe = cv.ax(114, 124, 58, 26)
    for _, r in am.iterrows():
        cs_ = r.cost_scenario
        colr = 'black' if cs_ == 'base-2024' else PATHS[cs_.split('-')[1]]
        mk = '*' if cs_ == 'base-2024' else ('o' if cs_.startswith('2030') else '^')
        axe.scatter(r.supply_cost_median, r.amp_median, s=10 + (r.monotone_share - .75) * 300, marker=mk, color=colr,
                    alpha=.85, edgecolors='white', lw=.5, zorder=3)
        lab = '2024' if cs_ == 'base-2024' else cs_.split('-')[0]
        left = cs_ == '2035-conservative'
        axe.text(r.supply_cost_median + (-1.6 if left else 1.6), r.amp_median - (.04 if left else 0), lab,
                 fontsize=4.6, va='center', ha='right' if left else 'left', color=colr)
    axe.set_xlim(70, 118)
    axe.set_ylim(1, 1.8)
    axe.tick_params(labelsize=5.2)
    axe.set_xlabel('Supply cost without flexibility (USD/MWh)', fontsize=6, labelpad=1)
    axe.set_ylabel('Amplification,\n0→200 USD/t', fontsize=6, labelpad=1)
    guides(axe, 'both')
    axe.legend(handles=[Line2D([], [], color=pc, lw=0, marker='o', ms=3.2, label=p.capitalize())
                        for p, pc in PATHS.items()], loc='upper left', fontsize=4.6, handletextpad=.2,
               labelspacing=.25, borderaxespad=.3)
    cv.letter('e', 98, 119)

    export(fig, 'main4-carbon')
    csv(pd.DataFrame({'grid_id': dv.index, 'extra_saving_c200_vs_c0_usd_mwh': dv.values}), 'main4a')
    csv(pd.DataFrame(tab_b), 'main4b')
    csv(rows_c, 'main4c')
    csv(pd.DataFrame(rows_d), 'main4d')
    csv(am[['cost_scenario', 'supply_cost_median', 'amp_median', 'monotone_share']], 'main4e')
    return dv.describe()


def main():
    setup()
    prepare()
    cg = pd.read_parquet(SEC4 / 'fig4-grid-carbon.parquet')
    cg['use'] = cg.scenario.str[2:]
    lg = pd.read_parquet(SEC4 / 'fig4-grid-lc.parquet')
    print(learning_figure(lg))
    print(carbon_figure(cg))


if __name__ == '__main__':
    main()
