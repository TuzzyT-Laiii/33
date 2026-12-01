"""图1（结果稿 v42）：现有运营模式下的需求侧柔性潜力，面板按 1.1–1.4 论据排列。

1.1 b 调节潜力（不可推迟 / 可推迟 / 峰值余量）。
1.2 a 训练机群节省全球地图 + 纬度条；c 11 情境节省分布；e 现状节省从哪里来（瀑布图 + 五类用途分项）。
1.3 d 11 情境减排（右侧并列电网接入容量削减）。
1.4 f 现状柔性与规划阶段减配的节省（对数轴）；g 为柔性加卡的算例比例随卡价下降的变化。
归因散点、减配后减排与接入容量对比、成本基数分解移到补充图 S2（plot_stable_limited_figS2.py）。
减排、接入容量与减配数据见 results/fig1-v42-20261130（analysis/prepare_fig1_v42.py 生成）。
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from stable_limited_figs_common import (COLORS, DARK, GROUP, LAND, REPRESENTATIVES, SCENARIOS, SECTION1, SEQ,
                                        baseline, colorbar, csv, draw_map, export, guides, latitude_strip, paired,
                                        panel, scenario_axis, setup, shade, task_layers, use)

W, H = 180, 262          # 画布 mm
V42 = SECTION1.parent / 'fig1-v42-20261130'
DECOMP = SECTION1.parent / 'supply-cost-decomposition-20261119'
FLOW = [('grid_energy', 'Grid energy', '#1B3F70'), ('grid_capacity', 'Grid connection capacity', '#46A6B5'),
        ('carbon', 'Carbon cost', '#7FC3AE'), ('storage', 'Storage', '#C9A646')]
RE_COLOR = '#C0623F'
EM_COLOR = '#17646C'
CAP_COLOR = '#C0623F'


def box(fig, x, top, w, h, **kw):
    """按 mm 指定位置（左、上、宽、高）添加坐标轴。"""
    return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H], **kw)


def fy(top):
    return 1 - top / H


def light(s, k=.55):
    return tuple(np.array(mpl.colors.to_rgb(shade(s))) * (1 - k) + k)


def rows_axis(ax, y, xlabel=None):
    ax.set_ylim(-.6, len(y) - .4)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel)


def waterfall(ax):
    """全部机群逐格均值（USD/MWh）：四项供能成本节省逐级累加为毛节省，扣除多建风光后为净节省；柱下注明机制。"""
    a = pd.read_csv(DECOMP / 'sec1-3-all.csv').set_index('intensity_of_max').loc[0]
    med = lambda c: a[c + '_median'] * 100
    v = {k: a[f'{k}_saving_mean_usd_mwh'] for k, _, _ in FLOW}
    re, net = -a.renewables_saving_mean_usd_mwh, a.saving_mean_usd_mwh
    gross = sum(v.values())
    notes = {'grid_energy': f'grid share\n{med("seq_grid_share"):.0f}% → {med("joint_grid_share"):.0f}%',
             'grid_capacity': f'of peak load\n{med("seq_grid_cap_over_peak"):.0f}% → {med("joint_grid_cap_over_peak"):.0f}%',
             'carbon': 'tracks grid\npurchase',
             'storage': f'hours\n{a.seq_storage_h_median:.2f} → {a.joint_storage_h_median:.2f}'}
    names = {'grid_energy': 'Grid\nenergy', 'grid_capacity': 'Grid\ncapacity', 'carbon': 'Carbon\ncost',
             'storage': 'Storage'}
    w = .62
    x, base, rows = 0, 0., []
    for k, _, col in FLOW:
        ax.bar(x, v[k], bottom=base, width=w, color=col, lw=0, zorder=3)
        ax.plot([x + w / 2, x + 1 - w / 2], [base + v[k]] * 2, color='#9A9A9A', lw=.5, ls=(0, (2, 1.5)), zorder=2)
        ax.text(x, base + v[k] + .25, f'+{v[k]:.1f}', ha='center', va='bottom', fontsize=5.8, fontweight='bold', color=col)
        ax.text(x, -1.1, names[k], ha='center', va='top', fontsize=5.8, color=DARK)
        ax.text(x, -5.2, notes[k], ha='center', va='top', fontsize=4.9, color='#6A6A6A', linespacing=1.1)
        rows.append({'step': k, 'usd_mwh': v[k], 'share_of_net_pct': a[f'{k}_share_of_net_pct']})
        base += v[k]
        x += 1
    ax.bar(x, gross, width=w, color='#8C8C8C', lw=0, zorder=3)
    ax.text(x, gross + .25, f'{gross:.1f}', ha='center', va='bottom', fontsize=5.8, fontweight='bold', color='#5A5A5A')
    ax.text(x, -1.1, 'Gross\nsaving', ha='center', va='top', fontsize=5.8, color=DARK)
    ax.plot([x + w / 2, x + 1 - w / 2], [gross] * 2, color='#9A9A9A', lw=.5, ls=(0, (2, 1.5)), zorder=2)
    x += 1
    ax.bar(x, -re, bottom=gross, width=w, color=RE_COLOR, lw=0, zorder=3)
    ax.text(x, gross + .25, f'−{re:.1f}', ha='center', va='bottom', fontsize=5.8, fontweight='bold', color=RE_COLOR)
    ax.text(x, -1.1, 'Extra wind\n& solar', ha='center', va='top', fontsize=5.8, color=DARK)
    ax.text(x, -5.2, f'solar MW/MW\n{a.seq_pv_per_mw_median:.1f} → {a.joint_pv_per_mw_median:.1f}', ha='center',
            va='top', fontsize=4.9, color='#6A6A6A', linespacing=1.1)
    ax.plot([x + w / 2, x + 1 - w / 2], [net] * 2, color='#9A9A9A', lw=.5, ls=(0, (2, 1.5)), zorder=2)
    x += 1
    ax.bar(x, net, width=w, color=DARK, lw=0, zorder=3)
    ax.text(x, net + .25, f'{net:.1f}', ha='center', va='bottom', fontsize=6.2, fontweight='bold', color=DARK)
    ax.text(x, -1.1, 'Net\nsaving', ha='center', va='top', fontsize=5.8, color=DARK, fontweight='bold')
    ax.text(x, -5.2, f'{net / a.supply_cost_mean_usd_mwh * 100:.1f}% of\nsupply cost',
            ha='center', va='top', fontsize=4.9, color='#6A6A6A', linespacing=1.1)
    rows += [{'step': 'gross', 'usd_mwh': gross}, {'step': 'renewables', 'usd_mwh': -re,
             'share_of_net_pct': a.renewables_share_of_net_pct}, {'step': 'net', 'usd_mwh': net, 'share_of_net_pct': 100}]
    ax.set_xlim(-.6, x + .6)
    ax.set_ylim(0, 15.5)
    ax.set_xticks([])
    ax.set_yticks([0, 5, 10, 15])
    ax.set_ylabel('USD per MWh, all fleets')
    guides(ax, 'y')
    return pd.DataFrame(rows)


def by_use(ax):
    """五类用途：四项节省向右堆叠、多建风光向左，菱形为净节省（USD/MWh，逐格均值）。"""
    u = pd.read_csv(DECOMP / 'sec1-3-by-use.csv')
    u = u[u.intensity_of_max.eq(0)].set_index('use').loc[['HPC', 'CLD', 'SAI', 'TRN', 'INF']]
    y = np.arange(len(u))[::-1]
    rows = []
    for yi, (k, r) in zip(y, u.iterrows()):
        left = 0.
        for c, _, col in FLOW:
            val = r[f'{c}_saving_mean_usd_mwh']
            ax.barh(yi, val, left=left, height=.58, color=col, lw=0, zorder=3)
            left += val
        ax.barh(yi, r.renewables_saving_mean_usd_mwh, height=.58, color=RE_COLOR, lw=0, zorder=3)
        ax.scatter(r.saving_mean_usd_mwh, yi, marker='D', s=12, color='white', edgecolors=DARK, lw=.7, zorder=4)
        ax.text(left + .4, yi, f'{r.saving_mean_usd_mwh:.1f}', va='center', fontsize=5.4, fontweight='bold', color=DARK)
        rows.append({'use': k, **{f'{c}_usd_mwh': r[f'{c}_saving_mean_usd_mwh'] for c, _, _ in FLOW},
                     'renewables_usd_mwh': r.renewables_saving_mean_usd_mwh, 'net_usd_mwh': r.saving_mean_usd_mwh})
    ax.axvline(0, color='#8C8C8C', lw=.5, zorder=2)
    ax.set_yticks(y, [GROUP[k] for k in u.index], fontsize=5.8)
    for t, k in zip(ax.get_yticklabels(), u.index):
        t.set_color(COLORS[k])
        t.set_fontweight('bold')
    ax.tick_params(axis='y', length=0, pad=2)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(-6.5, 26)
    ax.set_xticks([-5, 0, 5, 10, 15, 20, 25])
    ax.set_xlabel('USD per MWh')
    guides(ax)
    return pd.DataFrame(rows)


def downsizing():
    """规划阶段“允许增减卡 + 联合调度”（I=0）：逐格总节省、供能侧节省、设备节省与每 MWh 机群设备成本（facts_v38 口径）。"""
    u = pd.read_parquet(V42 / 'upper-i0-paired.parquet').set_index(['grid_id', 'scenario'])
    cap = pd.read_parquet(SECTION1.parent / 'pending-results-20261116/global-capacity.parquet') \
        .set_index(['grid_id', 'scenario']).reindex(u.index)
    unit = cap.equipment_saving_feasible_usd_year / (cap.servers_A - cap.servers_C_feasible)
    u['base_eq'] = unit * cap.servers_A / cap.E0_mwh_year
    u['equip'] = u.V_total - u.V_supply
    u['eq_pct'] = 100 * u.equip / u.base_eq
    u['r_em'] = u.dEm / u.dEm_now
    u['r_cap'] = u.dCap / u.dCap_now
    return u.reset_index()


def main():
    setup()
    p = paired()
    p0 = p[p.intensity_of_max.eq(0)].merge(baseline()[['grid_id', 'scenario', 'grid_mwh0']], on=['grid_id', 'scenario'])
    p0['grid_share'] = 100 * p0.grid_mwh0 / p0.facility_mwh0
    env = pd.read_parquet(V42 / 'sec1-env-i0.parquet')
    env['dEm_kg'] = env.dEm * 1000
    up = downsizing()
    y = np.arange(len(SCENARIOS))[::-1].astype(float)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    # ================= a 地图 + 纬度条（1.2）
    norm = mpl.colors.Normalize(0, 30)
    dtrn = p0[p0.scenario.eq('D-TRN')].set_index('grid_id')
    ax_map, _ = draw_map(fig, [5 / W, fy(66), 133 / W, 62 / H], dtrn.saving_usd_mwh, SEQ, norm, lon_labels=False)
    frames = [(GROUP[use(s)], COLORS[use(s)], p0.loc[p0.scenario.eq(s), ['lat', 'saving_usd_mwh']]
               .rename(columns={'saving_usd_mwh': 'value'}), s == 'D-TRN') for s in REPRESENTATIVES]
    ax_lat, lat_rows = latitude_strip(fig, ax_map, 14 / W, frames, 'USD/MWh', xlim=(0, 30))
    ax_lat.set_xticks([0, 10, 20, 30])
    handles = [Line2D([], [], color=COLORS[use(s)], lw=1.1, label=GROUP[use(s)] + ('' if s[0] == 'A' else '\n(GPU-heavy)'))
               for s in REPRESENTATIVES] + [Patch(facecolor=LAND, label='No eligible\ngrid cell')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(159 / W, fy(5)), fontsize=5.4, handlelength=1.2,
               labelspacing=.5, borderaxespad=0)
    colorbar(fig, [36 / W, fy(70), 68 / W, 1.4 / H], SEQ, norm, [0, 5, 10, 15, 20, 25, 30],
             'Flexibility saving, LLM training · GPU-heavy (USD per MWh of electricity)', extend='max')
    panel(fig, 'a', .008, fy(2))

    # ================= 第二行：b 调节潜力 | c 节省分布 | d 减排 + 接入容量（共用 11 行情境）
    T2, H2 = 86, 46
    ax_b = box(fig, 38, T2, 32, H2)
    potential = []
    for yi, s in zip(y, SCENARIOS):
        rigid, defer, k = task_layers(s)
        r_pct, d_pct = rigid.mean() / k * 100, defer.mean() / k * 100
        u = r_pct + d_pct
        ax_b.barh(yi, r_pct, height=.66, color=tuple(np.array(mpl.colors.to_rgb(shade(s))) * .7), lw=0)
        ax_b.barh(yi, d_pct, left=r_pct, height=.66, color=shade(s), lw=0)
        ax_b.barh(yi, 100 - u, left=u, height=.66, color='#F1F1F1', edgecolor='#B5B5B5', lw=.35)
        ax_b.text(r_pct + d_pct / 2, yi, f'{d_pct:.0f}', ha='center', va='center', fontsize=5.2, color='white')
        ax_b.text((100 + u) / 2, yi, f'{100 - u:.0f}', ha='center', va='center', fontsize=5.2)
        potential.append({'scenario': s, 'non_deferrable_pct_K': r_pct, 'deferrable_pct_K': d_pct,
                          'headroom_pct_K': 100 - u})
    ax_b.set_xlim(0, 100)
    ax_b.set_xticks([0, 50, 100])
    ax_b.set_ylim(-.6, len(y) - .4)
    ax_b.spines['left'].set_visible(False)
    scenario_axis(ax_b, SCENARIOS, y, outer=-.4)
    ax_b.set_xlabel('Share of task-power peak (%)')
    ax_b.legend(handles=[Patch(facecolor='#5A5A5A', label='Non-deferrable'),
                         Patch(facecolor='#8C8C8C', label='Deferrable'),
                         Patch(facecolor='#F1F1F1', edgecolor='#B5B5B5', label='Headroom')],
                loc='upper center', bbox_to_anchor=(.3, -.2), ncol=3, handlelength=.9, columnspacing=.6, fontsize=5.2)
    panel(fig, 'b', .008, fy(T2 - 4))

    ax_c = box(fig, 76, T2, 30, H2)
    xs = np.linspace(0, 32, 400)
    ridge = []
    for yi, s in zip(y, SCENARIOS):
        v = p0.loc[p0.scenario.eq(s), 'saving_usd_mwh'].to_numpy()
        dens = gaussian_kde(v, bw_method=.25)(xs)
        dens = dens / dens.max() * 1.45
        base = yi - .33
        ax_c.fill_between(xs, base, base + dens, color=shade(s), alpha=.9, lw=0, zorder=20 - yi)
        ax_c.plot(xs, base + dens, color='white', lw=.5, zorder=20 - yi)
        med = np.median(v)
        ax_c.plot([med, med], [base, base + np.interp(med, xs, dens)], color=DARK, lw=.7, zorder=21 - yi)
        ridge.append(pd.DataFrame({'scenario': s, 'x_usd_mwh': xs, 'density_scaled': dens, 'median': med}))
    ax_c.set_xlim(0, 32)
    ax_c.set_ylim(-.6, len(y) + .5)
    ax_c.set_yticks([])
    ax_c.spines['left'].set_visible(False)
    ax_c.set_xlabel('Flexibility saving (USD/MWh)')
    guides(ax_c)
    panel(fig, 'c', 72 / W, fy(T2 - 4))

    # d 减排：P10–P90 细线、四分位粗线、中位数点，右侧为占购电排放比例
    ax_d = box(fig, 112, T2, 30, H2)
    em_rows = []
    for yi, s in zip(y, SCENARIOS):
        e = env.loc[env.scenario.eq(s)]
        q = e.dEm_kg.quantile([.1, .25, .5, .75, .9])
        ax_d.plot([q[.1], q[.9]], [yi, yi], color=light(s, .35), lw=.7, solid_capstyle='butt')
        ax_d.plot([q[.25], q[.75]], [yi, yi], color=shade(s), lw=3.2, solid_capstyle='butt')
        ax_d.scatter(q[.5], yi, s=9, color='white', edgecolors=DARK, lw=.6, zorder=3)
        pc = e.dEm_pct.median()
        ax_d.text(78, yi, f'{pc:.0f}%', va='center', ha='right', fontsize=5.2, color=EM_COLOR)
        em_rows.append({'scenario': s, 'p10': q[.1], 'p25': q[.25], 'median': q[.5], 'p75': q[.75], 'p90': q[.9],
                        'median_pct_of_purchase_emissions': pc})
    ax_d.text(78, len(y) - .5, 'Share of\npurchase', ha='right', va='bottom', fontsize=4.8, color=EM_COLOR)
    ax_d.set_xlim(0, 80)
    ax_d.set_xticks([0, 20, 40, 60])
    rows_axis(ax_d, y, 'Emission reduction\n(kg CO$_2$ per MWh)')
    guides(ax_d)
    panel(fig, 'd', 108 / W, fy(T2 - 4))

    # d 右半：接入容量削减（中位数横条 + 四分位须），与减排同属 1.3，不另编号
    ax_e = box(fig, 148, T2, 26, H2)
    cap_rows = []
    for yi, s in zip(y, SCENARIOS):
        e = env.loc[env.scenario.eq(s), 'dCap_pct']
        q = e.quantile([.25, .5, .75])
        ax_e.barh(yi, q[.5], height=.62, color=light(s, .25), lw=0)
        ax_e.plot([q[.25], q[.75]], [yi, yi], color=DARK, lw=.6)
        ax_e.text(q[.75] + 1.5, yi, f'{q[.5]:.0f}', va='center', fontsize=5.2, color=DARK)
        cap_rows.append({'scenario': s, 'p25': q[.25], 'median': q[.5], 'p75': q[.75]})
    ax_e.set_xlim(0, 52)
    ax_e.set_xticks([0, 20, 40])
    rows_axis(ax_e, y, 'Grid connection\ncapacity avoided (%)')
    guides(ax_e)

    # ================= e 现状节省从哪里来（1.2）：左瀑布图（全部机群），右五类用途分项
    T4, H4 = 152, 26
    flows = waterfall(box(fig, 16, T4, 86, H4))
    uses = by_use(box(fig, 132, T4, 44, H4))
    fig.legend(handles=[Patch(color=col, label=lab) for _, lab, col in FLOW] + [Patch(color=RE_COLOR, label='Extra wind & solar'),
                        Line2D([], [], marker='D', ls='none', markerfacecolor='white', markeredgecolor=DARK, markersize=3, label='Net saving')],
               loc='lower left', bbox_to_anchor=(112 / W, fy(T4 - 1)), ncol=3, fontsize=5, handlelength=.9,
               columnspacing=.7, borderaxespad=0)
    panel(fig, 'e', .008, fy(T4 - 4))

    # ================= 第四行：f 少配算力比例 + 现状 vs 减配节省（对数轴）| g 机群 × 卡价的加卡比例 + 待机功耗（1.4）
    T5, H5 = 206, 44
    ax_cut = box(fig, 38, T5, 15, H5)
    cut = up.groupby('scenario').cut.median()
    for yi, s in zip(y, SCENARIOS):
        ax_cut.barh(yi, cut[s], height=.62, color=light(s, .25), lw=0)
        ax_cut.text(cut[s] + 1.2, yi, f'{cut[s]:.0f}', va='center', fontsize=5, color=DARK)
    ax_cut.set_xlim(0, 45)
    ax_cut.set_xticks([0, 20, 40])
    ax_cut.set_ylim(-.6, len(y) - .4)
    ax_cut.spines['left'].set_visible(False)
    scenario_axis(ax_cut, SCENARIOS, y, outer=-.87)
    ax_cut.set_xlabel('Servers\navoided (%)')
    guides(ax_cut)

    ax_i = box(fig, 57, T5, 50, H5)
    now = env.groupby('scenario').V.quantile([.1, .5, .9]).unstack()
    tot = up.groupby('scenario').V_total.quantile([.1, .5, .9]).unstack()
    sup = up.groupby('scenario').V_supply.median()
    i_rows = []
    for yi, s in zip(y, SCENARIOS):
        a, b_ = now.loc[s], tot.loc[s]
        ax_i.plot([a[.5], b_[.5]], [yi, yi], color=light(s, .5), lw=1.6, solid_capstyle='butt', zorder=1)
        ax_i.plot([a[.1], a[.9]], [yi, yi], color=DARK, lw=.6, zorder=2)
        ax_i.plot([b_[.1], b_[.9]], [yi, yi], color=DARK, lw=.6, zorder=2)
        ax_i.scatter(a[.5], yi, s=11, color='white', edgecolors=DARK, lw=.6, zorder=3)
        ax_i.scatter(sup[s], yi, s=9, marker='D', color=COLORS['SAI'], lw=0, zorder=3)
        ax_i.scatter(b_[.5], yi, s=13, marker='s', color=shade(s), edgecolors='white', lw=.3, zorder=3)
        ax_i.text(b_[.9] * 1.12, yi, f'×{b_[.5] / a[.5]:.0f}', va='center', fontsize=5.2, color=COLORS[use(s)])
        i_rows.append({'scenario': s, 'servers_avoided_pct': cut[s], 'current_p10': a[.1], 'current_median': a[.5],
                       'current_p90': a[.9], 'supply_side_median': sup[s], 'downsizing_p10': b_[.1],
                       'downsizing_median': b_[.5], 'downsizing_p90': b_[.9], 'ratio': b_[.5] / a[.5]})
    ax_i.set_xscale('log')
    ax_i.set_xlim(1.5, 2000)
    ax_i.set_xticks([3, 10, 30, 100, 300, 1000], ['3', '10', '30', '100', '300', '1,000'])
    ax_i.minorticks_off()
    ax_i.set_ylim(-.6, len(y) - .4)
    ax_i.set_yticks([])
    ax_i.spines['left'].set_visible(False)
    ax_i.set_xlabel('Saving (USD per MWh, log scale)')
    guides(ax_i)
    ax_i.legend(handles=[Line2D([], [], marker='o', ls='none', markerfacecolor='white', markeredgecolor=DARK,
                                markersize=3.4, label='Current flexibility'),
                         Line2D([], [], marker='s', ls='none', color='#8C8C8C', markersize=3.4,
                                label='Downsizing, total'),
                         Line2D([], [], color=DARK, lw=.6, label='P10–P90 across cells'),
                         Line2D([], [], marker='D', ls='none', color=COLORS['SAI'], markersize=2.8,
                                label='Downsizing, supply side')],
                loc='lower left', bbox_to_anchor=(-.02, 1.01), ncol=2, handlelength=1.2, columnspacing=.8,
                fontsize=5, borderaxespad=0, labelspacing=.3)
    panel(fig, 'f', .008, fy(T5 - 8))

    # g：行为机群（按待机功耗从低到高），列为卡价（占市价 %），格内为加卡算例比例（闲置卡可关机，最有利于加卡）；
    #    0.5%–3% 为全球 294 格角点（0.5%、2% 为 12-01 补算），20%–200% 为八城市检验；右列为每承接 1 MW 柔性任务的待机功耗
    ac = pd.read_csv(V42 / 'add-card-global.csv', encoding='utf-8-sig')
    bu = pd.read_csv(V42 / 'add-card-global-by-use.csv', encoding='utf-8-sig')
    bu = bu[bu.idle_scale.eq(0)].assign(m=lambda t: t.m.round(4)).set_index(['use', 'm']).share_adding
    a0 = ac[ac.idle_scale.eq(0)].assign(m=lambda t: t.m.round(4)).set_index('m').share_adding
    city = pd.read_csv(V42 / 'add-card-city.csv', encoding='utf-8-sig')
    c0 = city[city.idle_scale.eq(0)].set_index('m')
    sb = pd.read_csv(V42 / 'standby-per-mw.csv', encoding='utf-8-sig')
    sb = sb.assign(use=sb.scenario.str[2:]).groupby('use').standby_mw_per_mw.agg(['min', 'max'])
    rows_g = ['All', 'HPC', 'CLD', 'TRN', 'SAI', 'INF']
    cols = [.005, .01, .02, .03, .2, .5, 1., 2.]
    xpos = [0, 1, 2, 3, 4.4, 5.4, 6.4, 7.4]
    gnorm = mpl.colors.Normalize(0, 100)
    ax_g = box(fig, 128, T5, 49, H5)
    g_rows = []
    for i, u in enumerate(rows_g):
        for x, m in zip(xpos, cols):
            if m > .03:
                v = 100 * c0.loc[m, 'cases_adding'] / c0.loc[m, 'cases']
            elif u == 'All':
                v = 100 * a0.get(m, np.nan)
            else:
                v = 100 * bu.get((u, m), np.nan)
            g_rows.append({'group': u, 'card_price_pct_of_market': m * 100, 'share_adding_pct': v})
            if np.isnan(v):
                ax_g.add_patch(Rectangle((x - .46, i - .44), .92, .88, facecolor='#F4F4F4', lw=0))
                ax_g.text(x, i, '–', ha='center', va='center', fontsize=4.6, color='#9A9A9A')
                continue
            ax_g.add_patch(Rectangle((x - .46, i - .44), .92, .88, facecolor=SEQ(gnorm(v)), lw=0))
            ax_g.text(x, i, f'{v:.1f}' if 0 < v < 1 else f'{v:.0f}', ha='center', va='center', fontsize=4.6,
                      color='white' if v > 50 else DARK, fontweight='bold' if v > 0 else 'normal')
        rng = '' if u == 'All' else (f'{sb.loc[u, "min"]:.2f}' if sb.loc[u, 'max'] - sb.loc[u, 'min'] < .01
                                     else f'{sb.loc[u, "min"]:.2f}–{sb.loc[u, "max"]:.2f}')
        ax_g.text(8.15, i, rng, ha='left', va='center', fontsize=4.8, color=DARK)
    ax_g.text(8.15, -.95, 'Standby\nMW per MW', ha='left', va='bottom', fontsize=4.6, color=DARK, linespacing=1.05)
    for x0, x1, lab in ((0, 3, 'Global, 294 cells'), (4.4, 7.4, 'Eight cities')):
        ax_g.plot([x0 - .4, x1 + .4], [-.75, -.75], color='#8C8C8C', lw=.5, clip_on=False)
        ax_g.text((x0 + x1) / 2, -.85, lab, ha='center', va='bottom', fontsize=4.8, color=DARK)
    ax_g.set_xlim(-.55, 10.4)
    ax_g.set_ylim(len(rows_g) - .5, -1.3)
    ax_g.set_xticks(xpos, ['0.5', '1', '2', '3', '20', '50', '100', '200'], fontsize=5)
    ax_g.set_yticks(range(len(rows_g)), ['All fleets'] + [GROUP[u] for u in rows_g[1:]], fontsize=5.2)
    for t, u in zip(ax_g.get_yticklabels(), rows_g):
        t.set_color('black' if u == 'All' else COLORS[u])
        t.set_fontweight('bold')
    ax_g.tick_params(length=0, pad=1.5)
    for sp in ax_g.spines.values():
        sp.set_visible(False)
    ax_g.set_xlabel('Card price (% of market), idle cards off', fontsize=5.6)
    ax_g.xaxis.set_label_coords(.37, -.11)
    panel(fig, 'g', 110 / W, fy(T5 - 8))

    export(fig, 'fig1')

    csv(dtrn.reset_index()[['grid_id', 'lat', 'lon', 'iso3', 'continent', 'saving_usd_mwh']], 'fig1a')
    csv(lat_rows, 'fig1a_latitude')
    csv(pd.DataFrame(potential), 'fig1b')
    csv(pd.concat(ridge), 'fig1c')
    csv(pd.DataFrame(em_rows), 'fig1d')
    csv(pd.DataFrame(cap_rows), 'fig1d_capacity')
    csv(flows, 'fig1e')
    csv(uses, 'fig1e_by_use')
    csv(pd.DataFrame(i_rows), 'fig1f')
    csv(pd.DataFrame(g_rows).merge(sb.reset_index().rename(columns={'use': 'group'}), how='left'), 'fig1g')


if __name__ == '__main__':
    print(main())
