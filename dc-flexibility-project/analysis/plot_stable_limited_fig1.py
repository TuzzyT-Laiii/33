"""图1（结果稿 v42）：现有运营模式下的需求侧柔性潜力，面板按 1.1–1.4 论据排列。

1.1 b 调节潜力（不可推迟 / 可推迟 / 峰值余量）。
1.2 a 训练机群节省全球地图 + 纬度条；c 11 情境节省分布；f 节省与市电占比、风电占比；h 现状节省构成桑基图。
1.3 d 11 情境减排；e 电网接入容量削减；g 减排与电网碳强度。
1.4 i 现状柔性与规划阶段减配的节省（对数轴）；j 减配后的减排与接入容量相对现状；
    k 两者的成本基数与节省比例；l 为柔性加卡的情境比例随卡价下降的变化。
减排、接入容量与减配数据见 results/fig1-v42-20261130（analysis/prepare_fig1_v42.py 生成）。
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, spearmanr

from stable_limited_figs_common import (COLORS, DARK, GROUP, LAND, REPRESENTATIVES, SCENARIOS, SECTION1, SEQ,
                                        baseline, colorbar, csv, draw_map, export, guides, latitude_strip, paired,
                                        panel, scenario_axis, setup, shade, task_layers, use)

W, H = 180, 344          # 画布 mm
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


def band(ax, x0, x1, a0, b0, a1, b1, color, alpha=.55):
    t = np.linspace(0, 1, 80)
    s = (1 - np.cos(np.pi * t)) / 2
    x = x0 + (x1 - x0) * t
    ax.fill_between(x, a0 + (a1 - a0) * s, b0 + (b1 - b0) * s, color=color, alpha=alpha, lw=0, zorder=1)


def sankey(ax):
    """省下的各项供能成本（左）→ 毛节省（中）→ 净节省与多建风光的花销（右），单位 USD/MWh（全部机群逐格均值）。"""
    a = pd.read_csv(DECOMP / 'sec1-3-all.csv').set_index('intensity_of_max').loc[0]
    v = {k: a[f'{k}_saving_mean_usd_mwh'] for k, _, _ in FLOW}
    pct = {k: a[f'{k}_share_of_net_pct'] for k, _, _ in FLOW}
    re, net = -a.renewables_saving_mean_usd_mwh, a.saving_mean_usd_mwh
    gross = sum(v.values())
    med = lambda c: a[c + '_median']
    notes = {'grid_energy': f'Grid share of electricity {med("seq_grid_share") * 100:.0f}% → {med("joint_grid_share") * 100:.0f}%',
             'grid_capacity': f'Grid capacity {med("seq_grid_cap_over_peak") * 100:.0f}% → {med("joint_grid_cap_over_peak") * 100:.0f}% of peak load',
             'carbon': 'Follows the smaller grid purchase',
             'storage': f'Storage {med("seq_storage_h"):.2f} → {med("joint_storage_h"):.2f} h of load'}
    gap, w = .75, .03
    xl, xm, xr = 0., .5, 1.
    top = gross + gap * (len(FLOW) - 1)
    m_top = top - (top - gross) / 2
    y_left, y_mid = top, m_top
    for k, name, col in FLOW:
        h = v[k]
        ax.add_patch(Rectangle((xl - w, y_left - h), w, h, color=col, lw=0, zorder=3))
        band(ax, xl, xm - w / 2, y_left - h, y_left, y_mid - h, y_mid, col)
        ax.text(xl - w - .015, y_left - h / 2 + .18, f'{name}  {h:.1f}  ({pct[k]:.0f}%)', ha='right', va='bottom',
                fontsize=6.4, fontweight='bold', color=col)
        ax.text(xl - w - .015, y_left - h / 2 + .1, notes[k], ha='right', va='top', fontsize=5.6, color=col)
        y_left -= h + gap
        y_mid -= h
    ax.add_patch(Rectangle((xm - w / 2, m_top - gross), w, gross, color='#5A5A5A', lw=0, zorder=3))
    ax.text(xm, m_top + .35, f'Gross saving {gross:.1f}', ha='center', va='bottom', fontsize=6.4, fontweight='bold',
            color='#3A3A3A')
    ax.add_patch(Rectangle((xr, m_top - net), w, net, color=DARK, lw=0, zorder=3))
    band(ax, xm + w / 2, xr, m_top - net, m_top, m_top - net, m_top, '#4A4A4A', alpha=.45)
    re_top = m_top - net - 1.4
    ax.add_patch(Rectangle((xr, re_top - re), w, re, color=RE_COLOR, lw=0, zorder=3))
    band(ax, xm + w / 2, xr, m_top - gross, m_top - net, re_top - re, re_top, RE_COLOR, alpha=.6)
    ax.text(xr + w + .015, m_top - net / 2 + .2, f'Net saving {net:.1f} USD/MWh', ha='left', va='bottom',
            fontsize=7, fontweight='bold', color=DARK)
    ax.text(xr + w + .015, m_top - net / 2 + .05,
            f'= {net / a.supply_cost_mean_usd_mwh * 100:.1f}% of supply cost ({a.supply_cost_mean_usd_mwh:.0f} USD/MWh)',
            ha='left', va='top', fontsize=6, color=DARK)
    ax.text(xr + w + .015, re_top - re / 2, f'Extra wind and solar  −{re:.1f}  ({-a.renewables_share_of_net_pct:.0f}%)\n'
            f'Solar {med("seq_pv_per_mw"):.1f} → {med("joint_pv_per_mw"):.1f} MW per MW load', ha='left', va='center',
            fontsize=6, fontweight='bold', color=RE_COLOR)
    ax.set_xlim(-.62, 1.62)
    ax.set_ylim(-.3, top + 1.0)
    ax.axis('off')
    rows = [{'node': k, 'usd_mwh': v[k], 'share_of_net_pct': pct[k]} for k, _, _ in FLOW]
    rows += [{'node': 'gross', 'usd_mwh': gross}, {'node': 'renewables', 'usd_mwh': -re,
             'share_of_net_pct': a.renewables_share_of_net_pct}, {'node': 'net', 'usd_mwh': net, 'share_of_net_pct': 100}]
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

    # ================= 第二行：b 调节潜力 | c 节省分布 | d 减排 | e 接入容量（共用 11 行情境）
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

    # e 接入容量削减：中位数横条 + 四分位须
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
    panel(fig, 'e', 144 / W, fy(T2 - 4))

    # ================= 第三行：f 节省 vs 市电占比（1.2）| g 减排 vs 电网碳强度（1.3）
    T3, H3 = 152, 36
    d = p0[p0.scenario.eq('D-TRN')]
    ax_f = box(fig, 14, T3, 56, H3)
    wnorm = mpl.colors.Normalize(0, 100)
    order = np.argsort(d.wind_share.to_numpy())
    ax_f.scatter(d.grid_share.to_numpy()[order], d.saving_usd_mwh.to_numpy()[order], s=1.4, lw=0,
                 c=d.wind_share.to_numpy()[order] * 100, cmap=SEQ, norm=wnorm, rasterized=True)
    bins = np.arange(0, 101, 5)
    b = d.groupby(pd.cut(d.grid_share, bins), observed=True).saving_usd_mwh.agg(['median', 'size'])
    b = b[b['size'] >= 60]
    ax_f.plot([i.mid for i in b.index], b['median'], color=DARK, lw=1.1)
    ax_f.set_xlim(0, 100)
    ax_f.set_ylim(0, 36)
    ax_f.set_xlabel('Grid electricity share without flexibility (%)')
    ax_f.set_ylabel('Saving, LLM training (USD/MWh)')
    rho_g = spearmanr(d.grid_share, d.saving_usd_mwh)[0]
    rho_w = spearmanr(d.wind_share, d.saving_usd_mwh)[0]
    ax_f.text(.97, .95, f'ρ = {rho_g:.2f}', transform=ax_f.transAxes, ha='right', va='top', fontsize=6)
    guides(ax_f, 'both')
    cax = box(fig, 72, T3, 1.3, H3)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=wnorm, cmap=SEQ), cax=cax)
    cb.outline.set_linewidth(.3)
    cax.tick_params(labelsize=5, length=1.5, width=.4, pad=1)
    cb.set_label('Wind share of optimal wind + PV (%)', fontsize=5.3, labelpad=2)
    panel(fig, 'f', .008, fy(T3 - 4))

    g = env.groupby('grid_id').agg(dEm=('dEm_kg', 'median'), ef=('carbon_t_mwh', 'first'),
                                   gs=('grid_share_seq', 'median'), cont=('continent', 'first'))
    g['ef'] *= 1000
    ax_g = box(fig, 108, T3, 56, H3)
    gnorm = mpl.colors.Normalize(0, 100)
    order = np.argsort(g.gs.to_numpy())
    ax_g.scatter(g.ef.to_numpy()[order], g.dEm.to_numpy()[order], s=1.4, lw=0, c=g.gs.to_numpy()[order],
                 cmap=SEQ, norm=gnorm, rasterized=True)
    eb = np.arange(0, 1001, 50)
    gb = g.groupby(pd.cut(g.ef, eb), observed=True).dEm.agg(['median', 'size'])
    gb = gb[gb['size'] >= 40]
    ax_g.plot([i.mid for i in gb.index], gb['median'], color=DARK, lw=1.1)
    rho_e = spearmanr(g.ef, g.dEm)[0]
    ax_g.text(.03, .95, f'ρ = {rho_e:.2f}', transform=ax_g.transAxes, ha='left', va='top', fontsize=6)
    cont = g.groupby('cont').dEm.median().sort_values(ascending=False)
    ax_g.text(.03, .74, '\n'.join(f'{c} {v:.0f}' for c, v in cont.items()), transform=ax_g.transAxes, ha='left',
              va='top', fontsize=4.8, color='#555555', linespacing=1.25)
    ax_g.text(.03, .78, 'Median by continent', transform=ax_g.transAxes, ha='left', va='bottom', fontsize=4.8,
              color='#555555', fontweight='bold')
    ax_g.set_xlim(0, 950)
    ax_g.set_ylim(0, 110)
    ax_g.set_xlabel('Grid carbon intensity (kg CO$_2$ per MWh)')
    ax_g.set_ylabel('Emission reduction, all fleets\n(kg CO$_2$ per MWh)')
    guides(ax_g, 'both')
    cax = box(fig, 166, T3, 1.3, H3)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=gnorm, cmap=SEQ), cax=cax)
    cb.outline.set_linewidth(.3)
    cax.tick_params(labelsize=5, length=1.5, width=.4, pad=1)
    cb.set_label('Grid share without flexibility (%)', fontsize=5.3, labelpad=2)
    panel(fig, 'g', 96 / W, fy(T3 - 4))

    # ================= h 桑基图（1.2）
    T4, H4 = 200, 34
    ax_h = box(fig, 5, T4, 170, H4)
    flows = sankey(ax_h)
    panel(fig, 'h', .008, fy(T4 - 3))

    # ================= 第五行：i 现状 vs 减配节省（对数轴）| j 减配后减排与接入容量相对现状
    T5, H5 = 248, 44
    ax_i = box(fig, 38, T5, 74, H5)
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
        i_rows.append({'scenario': s, 'current_p10': a[.1], 'current_median': a[.5], 'current_p90': a[.9],
                       'supply_side_median': sup[s], 'downsizing_p10': b_[.1], 'downsizing_median': b_[.5],
                       'downsizing_p90': b_[.9], 'ratio': b_[.5] / a[.5]})
    ax_i.set_xscale('log')
    ax_i.set_xlim(1.5, 2000)
    ax_i.set_xticks([3, 10, 30, 100, 300, 1000], ['3', '10', '30', '100', '300', '1,000'])
    ax_i.minorticks_off()
    ax_i.set_ylim(-.6, len(y) - .4)
    ax_i.spines['left'].set_visible(False)
    scenario_axis(ax_i, SCENARIOS, y, outer=-.19)
    ax_i.set_xlabel('Saving (USD per MWh, log scale)')
    guides(ax_i)
    ax_i.legend(handles=[Line2D([], [], marker='o', ls='none', markerfacecolor='white', markeredgecolor=DARK,
                                markersize=3.4, label='Current'),
                         Line2D([], [], marker='D', ls='none', color=COLORS['SAI'], markersize=2.8,
                                label='Downsizing, supply side'),
                         Line2D([], [], marker='s', ls='none', color='#8C8C8C', markersize=3.4,
                                label='Downsizing, total'),
                         Line2D([], [], color=DARK, lw=.6, label='P10–P90')],
                loc='lower left', bbox_to_anchor=(0, 1.01), ncol=4, handlelength=1.2, columnspacing=.8,
                fontsize=5.2, borderaxespad=0)
    panel(fig, 'i', .008, fy(T5 - 8))

    ax_j = box(fig, 126, T5, 48, H5)
    r = up.groupby('scenario')[['r_em', 'r_cap']].quantile([.25, .5, .75]).unstack()
    ax_j.axvspan(1, 2.4, color='#EEF5F4', lw=0, zorder=0)
    ax_j.axvline(1, color='#8C8C8C', lw=.6, zorder=1)
    j_rows = []
    for yi, s in zip(y, SCENARIOS):
        for col, off, mk, c in (('r_em', .16, 'o', EM_COLOR), ('r_cap', -.16, '^', CAP_COLOR)):
            ax_j.plot([r.loc[s, (col, .25)], r.loc[s, (col, .75)]], [yi + off] * 2, color=c, lw=.6, alpha=.7)
            ax_j.scatter(r.loc[s, (col, .5)], yi + off, s=10, marker=mk, color=c, lw=0, zorder=3)
        j_rows.append({'scenario': s, **{f'{c}_{q}': r.loc[s, (c, q)] for c in ('r_em', 'r_cap') for q in (.25, .5, .75)}})
    ax_j.set_xlim(.3, 2.4)
    ax_j.set_xticks([.5, 1, 1.5, 2], ['0.5×', '1×', '1.5×', '2×'])
    rows_axis(ax_j, y, 'Downsizing ÷ current flexibility\n(shaded: larger than current)')
    tot_em, tot_cap = up.dEm.median(), up.dCap.median()
    now_em, now_cap = up.dEm_now.median(), up.dCap_now.median()
    ax_j.legend(handles=[Line2D([], [], marker='o', ls='none', color=EM_COLOR, markersize=3,
                                label=f'Emission reduction ({now_em:.1f} → {tot_em:.1f} kg/MWh)'),
                         Line2D([], [], marker='^', ls='none', color=CAP_COLOR, markersize=3,
                                label=f'Capacity avoided ({now_cap:.1f}% → {tot_cap:.1f}%)')],
                loc='lower left', bbox_to_anchor=(-.02, 1.01), ncol=1, handlelength=1, fontsize=5.2, borderaxespad=0)
    panel(fig, 'j', 118 / W, fy(T5 - 8))

    # ================= 第六行：k 成本基数 × 节省比例（1.4）| l 为柔性加卡的情境比例（1.4）
    T6, H6 = 306, 30
    ax_k = box(fig, 14, T6, 60, H6)
    X, Y = np.meshgrid(np.linspace(0, 36, 200), np.logspace(np.log10(60), np.log10(6000), 200))
    Z = X / 100 * Y
    levels = [1, 3, 10, 30, 100, 300, 1000]
    ax_k.contourf(X, Y, Z, levels=levels, cmap=SEQ, norm=mpl.colors.LogNorm(1, 1000), alpha=.45, extend='both')
    cs = ax_k.contour(X, Y, Z, levels=levels, colors='white', linewidths=.5)
    ax_k.clabel(cs, fmt=lambda v: f'{v:g}', fontsize=4.6, inline=True)
    k_now = env.groupby('scenario')[['Vpct', 'base_cost']].median()
    k_dn = up.groupby('scenario')[['eq_pct', 'base_eq']].median()
    k_rows = []
    for s in SCENARIOS:
        x0, y0 = k_now.loc[s, 'Vpct'], k_now.loc[s, 'base_cost']
        x1, y1 = k_dn.loc[s, 'eq_pct'], k_dn.loc[s, 'base_eq']
        ax_k.annotate('', xy=(x1, y1), xytext=(x0, y0),
                      arrowprops=dict(arrowstyle='-', color=shade(s), lw=.6, shrinkA=1.5, shrinkB=1.5), zorder=3)
        ax_k.scatter(x0, y0, s=11, facecolors='white', edgecolors=COLORS[use(s)], lw=.7, zorder=4)
        ax_k.scatter(x1, y1, s=12, marker='s', color=shade(s), edgecolors='white', lw=.3, zorder=4)
        k_rows.append({'scenario': s, 'supply_cost_usd_mwh': y0, 'saving_share_of_supply_pct': x0,
                       'equipment_cost_usd_mwh': y1, 'saving_share_of_equipment_pct': x1})
    ax_k.set_yscale('log')
    ax_k.set_xlim(0, 36)
    ax_k.set_ylim(60, 6000)
    ax_k.set_yticks([100, 1000], ['100', '1,000'])
    ax_k.minorticks_off()
    ax_k.set_xlabel('Share of the cost base saved (%)')
    ax_k.set_ylabel('Cost base (USD/MWh)')
    ax_k.legend(handles=[Line2D([], [], marker='o', ls='none', markerfacecolor='white', markeredgecolor='#666666',
                                markersize=3.2, label='Current flexibility\n(supply cost)'),
                         Line2D([], [], marker='s', ls='none', color='#888888', markersize=3.2,
                                label='Downsizing\n(equipment cost)'),
                         ],
                loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=5, handletextpad=.4, borderaxespad=0,
                labelspacing=.9, facecolor='#D9E7E3', frameon=False)
    ax_k.text(1.04, .3, 'White lines: saving\n(USD/MWh) = share\n× cost base', transform=ax_k.transAxes,
              fontsize=5, color='#555555', va='top')
    panel(fig, 'k', .008, fy(T6 - 4))

    ac = pd.read_csv(V42 / 'add-card-global.csv', encoding='utf-8-sig')
    ax_l = box(fig, 126, T6, 48, H6)
    for idle, c, lab in ((0., '#1B3F70', 'Idle cards switched off'), (.1, '#46A6B5', 'Idle cards draw 10% power')):
        t = ac[ac.idle_scale.eq(idle)].sort_values('m')
        ax_l.plot(t.m * 100, t.share_adding * 100, color=c, lw=1, marker='o', markersize=2.6, label=lab)
    ax_l.set_xscale('log')
    ax_l.set_xticks([.5, 1, 2, 3], ['0.5', '1', '2', '3'])
    ax_l.minorticks_off()
    ax_l.set_xlim(.42, 3.6)
    ax_l.invert_xaxis()
    ax_l.set_ylim(-3, 100)
    ax_l.set_yticks([0, 25, 50, 75, 100])
    ax_l.set_xlabel('Card price (% of market price)')
    ax_l.set_ylabel('Cases adding cards (%)')
    ax_l.text(3.4, 60, 'At market price, or with\nidle cards on standby:\nno case adds cards', ha='left', va='center',
              fontsize=5, color='#555555')
    guides(ax_l, 'both')
    ax_l.legend(loc='upper left', bbox_to_anchor=(.2, 1.0), fontsize=5, handlelength=1.3, borderaxespad=.2)
    panel(fig, 'l', 118 / W, fy(T6 - 4))

    export(fig, 'fig1')

    csv(dtrn.reset_index()[['grid_id', 'lat', 'lon', 'iso3', 'continent', 'saving_usd_mwh']], 'fig1a')
    csv(lat_rows, 'fig1a_latitude')
    csv(pd.DataFrame(potential), 'fig1b')
    csv(pd.concat(ridge), 'fig1c')
    csv(pd.DataFrame(em_rows), 'fig1d')
    csv(pd.DataFrame(cap_rows), 'fig1e')
    csv(d[['grid_id', 'lat', 'lon', 'grid_share', 'wind_share', 'saving_usd_mwh']], 'fig1f')
    csv(g.reset_index(), 'fig1g')
    csv(flows, 'fig1h')
    csv(pd.DataFrame(i_rows), 'fig1i')
    csv(pd.DataFrame(j_rows), 'fig1j')
    csv(pd.DataFrame(k_rows), 'fig1k')
    csv(ac, 'fig1l')
    return rho_g, rho_w, rho_e, cont.round(1).to_dict()


if __name__ == '__main__':
    print(main())
