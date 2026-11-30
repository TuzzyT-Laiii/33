"""补充图 S2（结果稿 v44）：图 1 精简后移出的归因与解释面板。

a 训练机群逐网格节省与市电占比（点色风电占比），对应 1.2 地区差异；
b 逐网格减排与电网碳强度（点色市电占比，附大洲中位数），对应 1.3 减排的决定因素；
c 规划阶段减配后的减排与接入容量削减相对现状的倍数，对应 1.4“减排和接入容量不一定增加”；
d 现状柔性与减配的成本基数与节省比例，对应 1.4“两者相差一到两个数量级主要因为成本基数不同”。
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from plot_stable_limited_fig1 import CAP_COLOR, EM_COLOR, V42, downsizing
from stable_limited_figs_common import (COLORS, DARK, SCENARIOS, SEQ, baseline, csv, export, guides, paired, panel,
                                        scenario_axis, setup, shade, use)

W, H = 180, 118


def box(fig, x, top, w, h):
    return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H])


def fy(top):
    return 1 - top / H


def side_colorbar(fig, x, top, h, norm, label):
    cax = box(fig, x, top, 1.3, h)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=SEQ), cax=cax)
    cb.outline.set_linewidth(.3)
    cax.tick_params(labelsize=5, length=1.5, width=.4, pad=1)
    cb.set_label(label, fontsize=5.3, labelpad=2)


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

    # ---------------- a 节省 vs 市电占比（训练机群），点色为风电占比
    T1, H1 = 6, 38
    d = p0[p0.scenario.eq('D-TRN')]
    ax_a = box(fig, 14, T1, 56, H1)
    norm = mpl.colors.Normalize(0, 100)
    order = np.argsort(d.wind_share.to_numpy())
    ax_a.scatter(d.grid_share.to_numpy()[order], d.saving_usd_mwh.to_numpy()[order], s=1.4, lw=0,
                 c=d.wind_share.to_numpy()[order] * 100, cmap=SEQ, norm=norm, rasterized=True)
    b = d.groupby(pd.cut(d.grid_share, np.arange(0, 101, 5)), observed=True).saving_usd_mwh.agg(['median', 'size'])
    b = b[b['size'] >= 60]
    ax_a.plot([i.mid for i in b.index], b['median'], color=DARK, lw=1.1)
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 36)
    ax_a.set_xlabel('Grid electricity share without flexibility (%)')
    ax_a.set_ylabel('Saving, LLM training (USD/MWh)')
    rho_g = spearmanr(d.grid_share, d.saving_usd_mwh)[0]
    rho_w = spearmanr(d.wind_share, d.saving_usd_mwh)[0]
    ax_a.text(.97, .95, f'ρ = {rho_g:.2f}', transform=ax_a.transAxes, ha='right', va='top', fontsize=6)
    guides(ax_a, 'both')
    side_colorbar(fig, 72, T1, H1, norm, 'Wind share of optimal wind + PV (%)')
    panel(fig, 'a', .008, fy(T1 - 4))

    # ---------------- b 减排 vs 电网碳强度（逐网格取 11 类机群中位数），点色为市电占比
    g = env.groupby('grid_id').agg(dEm=('dEm_kg', 'median'), ef=('carbon_t_mwh', 'first'),
                                   gs=('grid_share_seq', 'median'), cont=('continent', 'first'))
    g['ef'] *= 1000
    ax_b = box(fig, 108, T1, 56, H1)
    order = np.argsort(g.gs.to_numpy())
    ax_b.scatter(g.ef.to_numpy()[order], g.dEm.to_numpy()[order], s=1.4, lw=0, c=g.gs.to_numpy()[order],
                 cmap=SEQ, norm=norm, rasterized=True)
    gb = g.groupby(pd.cut(g.ef, np.arange(0, 1001, 50)), observed=True).dEm.agg(['median', 'size'])
    gb = gb[gb['size'] >= 40]
    ax_b.plot([i.mid for i in gb.index], gb['median'], color=DARK, lw=1.1)
    rho_e = spearmanr(g.ef, g.dEm)[0]
    ax_b.text(.03, .95, f'ρ = {rho_e:.2f}', transform=ax_b.transAxes, ha='left', va='top', fontsize=6)
    cont = g.groupby('cont').dEm.median().sort_values(ascending=False)
    ax_b.text(.03, .78, 'Median by continent', transform=ax_b.transAxes, ha='left', va='bottom', fontsize=4.8,
              color='#555555', fontweight='bold')
    ax_b.text(.03, .74, '\n'.join(f'{c} {v:.0f}' for c, v in cont.items()), transform=ax_b.transAxes, ha='left',
              va='top', fontsize=4.8, color='#555555', linespacing=1.25)
    ax_b.set_xlim(0, 950)
    ax_b.set_ylim(0, 110)
    ax_b.set_xlabel('Grid carbon intensity (kg CO$_2$ per MWh)')
    ax_b.set_ylabel('Emission reduction, all fleets\n(kg CO$_2$ per MWh)')
    guides(ax_b, 'both')
    side_colorbar(fig, 166, T1, H1, norm, 'Grid share without flexibility (%)')
    panel(fig, 'b', 96 / W, fy(T1 - 4))

    # ---------------- c 减配后的减排与接入容量削减 ÷ 现状（逐格比值的中位数与四分位区间）
    T2, H2 = 66, 40
    ax_c = box(fig, 38, T2, 50, H2)
    r = up.groupby('scenario')[['r_em', 'r_cap']].quantile([.25, .5, .75]).unstack()
    ax_c.axvspan(1, 2.4, color='#EEF5F4', lw=0, zorder=0)
    ax_c.axvline(1, color='#8C8C8C', lw=.6, zorder=1)
    c_rows = []
    for yi, s in zip(y, SCENARIOS):
        for col, off, mk, c in (('r_em', .16, 'o', EM_COLOR), ('r_cap', -.16, '^', CAP_COLOR)):
            ax_c.plot([r.loc[s, (col, .25)], r.loc[s, (col, .75)]], [yi + off] * 2, color=c, lw=.6, alpha=.7)
            ax_c.scatter(r.loc[s, (col, .5)], yi + off, s=10, marker=mk, color=c, lw=0, zorder=3)
        c_rows.append({'scenario': s, **{f'{c}_{q}': r.loc[s, (c, q)] for c in ('r_em', 'r_cap') for q in (.25, .5, .75)}})
    ax_c.set_xlim(.3, 2.4)
    ax_c.set_xticks([.5, 1, 1.5, 2], ['0.5×', '1×', '1.5×', '2×'])
    ax_c.set_ylim(-.6, len(y) - .4)
    ax_c.spines['left'].set_visible(False)
    scenario_axis(ax_c, SCENARIOS, y, outer=-.28)
    ax_c.set_xlabel('Downsizing ÷ current flexibility\n(shaded: larger than current)')
    tot_em, tot_cap = up.dEm.median(), up.dCap.median()
    now_em, now_cap = up.dEm_now.median(), up.dCap_now.median()
    ax_c.legend(handles=[Line2D([], [], marker='o', ls='none', color=EM_COLOR, markersize=3,
                                label=f'Emission reduction ({now_em:.1f} → {tot_em:.1f} kg/MWh)'),
                         Line2D([], [], marker='^', ls='none', color=CAP_COLOR, markersize=3,
                                label=f'Capacity avoided ({now_cap:.1f}% → {tot_cap:.1f}%)')],
                loc='lower left', bbox_to_anchor=(-.02, 1.01), ncol=2, handlelength=1, fontsize=5.2, borderaxespad=0,
                columnspacing=.8)
    panel(fig, 'c', .008, fy(T2 - 6))

    # ---------------- d 成本基数 × 节省比例：现状柔性作用于供能成本，减配作用于机群设备成本
    ax_d = box(fig, 110, T2, 44, H2)
    X, Y = np.meshgrid(np.linspace(0, 36, 200), np.logspace(np.log10(60), np.log10(6000), 200))
    levels = [1, 3, 10, 30, 100, 300, 1000]
    ax_d.contourf(X, Y, X / 100 * Y, levels=levels, cmap=SEQ, norm=mpl.colors.LogNorm(1, 1000), alpha=.45,
                  extend='both')
    cs = ax_d.contour(X, Y, X / 100 * Y, levels=levels, colors='white', linewidths=.5)
    ax_d.clabel(cs, fmt=lambda v: f'{v:g}', fontsize=4.6, inline=True)
    k_now = env.groupby('scenario')[['Vpct', 'base_cost']].median()
    k_dn = up.groupby('scenario')[['eq_pct', 'base_eq']].median()
    d_rows = []
    for s in SCENARIOS:
        x0, y0 = k_now.loc[s, 'Vpct'], k_now.loc[s, 'base_cost']
        x1, y1 = k_dn.loc[s, 'eq_pct'], k_dn.loc[s, 'base_eq']
        ax_d.annotate('', xy=(x1, y1), xytext=(x0, y0),
                      arrowprops=dict(arrowstyle='-', color=shade(s), lw=.6, shrinkA=1.5, shrinkB=1.5), zorder=3)
        ax_d.scatter(x0, y0, s=11, facecolors='white', edgecolors=COLORS[use(s)], lw=.7, zorder=4)
        ax_d.scatter(x1, y1, s=12, marker='s', color=shade(s), edgecolors='white', lw=.3, zorder=4)
        d_rows.append({'scenario': s, 'supply_cost_usd_mwh': y0, 'saving_share_of_supply_pct': x0,
                       'equipment_cost_usd_mwh': y1, 'saving_share_of_equipment_pct': x1})
    ax_d.set_yscale('log')
    ax_d.set_xlim(0, 36)
    ax_d.set_ylim(60, 6000)
    ax_d.set_yticks([100, 1000], ['100', '1,000'])
    ax_d.minorticks_off()
    ax_d.set_xlabel('Share of the cost base saved (%)')
    ax_d.set_ylabel('Cost base (USD/MWh)')
    ax_d.legend(handles=[Line2D([], [], marker='o', ls='none', markerfacecolor='white', markeredgecolor='#666666',
                                markersize=3.2, label='Current flexibility\n(supply cost)'),
                         Line2D([], [], marker='s', ls='none', color='#888888', markersize=3.2,
                                label='Downsizing\n(equipment cost)')],
                loc='upper left', bbox_to_anchor=(1.03, 1.0), fontsize=5, handletextpad=.4, borderaxespad=0,
                labelspacing=.9)
    ax_d.text(1.05, .35, 'White lines:\nsaving (USD/MWh)\n= share × cost base', transform=ax_d.transAxes,
              fontsize=5, color='#555555', va='top')
    panel(fig, 'd', 98 / W, fy(T2 - 6))

    export(fig, 'figS2')
    csv(d[['grid_id', 'lat', 'lon', 'grid_share', 'wind_share', 'saving_usd_mwh']], 'figS2a')
    csv(g.reset_index(), 'figS2b')
    csv(pd.DataFrame(c_rows), 'figS2c')
    csv(pd.DataFrame(d_rows), 'figS2d')
    return rho_g, rho_w, rho_e, cont.round(1).to_dict()


if __name__ == '__main__':
    print(main())
