# -*- coding: utf-8 -*-
"""
Redraw Fig. 2 (a) and (b) separately for PGS^2Net.
"""
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D

DATA_DIR = r"plot_data\curves"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- 核心数据 ----------------
THICK = ["RSHD-thick", "SateHaze1K-thick", "RRSHID-thick", "CUHK-CR2"]
POOL_K, POOL_R0 = 2.208, 0.495
POOL_A = 0.00169

DENSITY_COLOR = {
    "thin": "#5DADE2",  # 天蓝 (对应 Thin)
    "moderate": "#F39C12",  # 橙黄 (对应 Moderate)
    "thick": "#D988B9",  # 浅紫/粉 (对应 Thick)
}

COLOR = {
    "RSHD-thick": "#2ECC71",  # 绿 (代表 Ours)
    "SateHaze1K-thick": "#F39C12",  # 橙黄
    "RRSHID-thick": "#5DADE2",  # 天蓝
    "CUHK-CR2": "#D988B9"  # 浅紫/粉
}

SHORT = {"RSHD-thick": "RSHD (Syn, Ours)", "SateHaze1K-thin": "SateHaze1K-thin",
         "SateHaze1K-moderate": "SateHaze1K-mod.", "SateHaze1K-thick": "SateHaze1K-thick",
         "RRSHID-thin": "RRSHID-thin", "RRSHID-moderate": "RRSHID-mod.",
         "RRSHID-thick": "RRSHID-thick", "CUHK-CR2": "CUHK-CR2 (Real)"}


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.2,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
        "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.minor.width": 0.55, "ytick.minor.width": 0.55,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.handlelength": 2.3,
        "legend.labelspacing": 0.22, "legend.borderaxespad": 0.25,
        "legend.handletextpad": 0.55,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def load(name):
    a = np.loadtxt(os.path.join(DATA_DIR, name + "_curve.txt"), delimiter=",", comments="#")
    return a[:, 0], a[:, 3]


def axes_base(ax):
    ax.axhline(0.0, color="0.5", lw=0.65, zorder=1)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    ax.set_xlabel(r"Normalized radial distance $r$")
    ax.set_ylabel(r"$\Delta(r)$ (hazy $-$ clear, $\times10^{-3}$)")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, name + "." + ext), dpi=600 if ext == "png" else None)
    print("saved", name)


# ===================================================================
# Fig 2 (a): 颜色代表浓度，线型代表数据集
# ===================================================================
def make_fig2a():
    style()
    fig, ax = plt.subplots(figsize=(4.8, 3.2))

    # SateHaze1K 用虚线 (--)
    for den in ["thin", "moderate", "thick"]:
        n = f"SateHaze1K-{den}"
        r, d = load(n)
        ax.plot(r, d * 1e3, color=DENSITY_COLOR[den], lw=1.4, ls="--", zorder=3)

    # RRSHID 用实线 (-)
    for den in ["thin", "moderate", "thick"]:
        n = f"RRSHID-{den}"
        r, d = load(n)
        ax.plot(r, d * 1e3, color=DENSITY_COLOR[den], lw=1.4, ls="-", zorder=3)

    axes_base(ax)
    ax.set_ylim(-2.25, 2.45)

    # 图例1：颜色代表浓度
    color_handles = [
        Line2D([0], [0], color=DENSITY_COLOR["thin"], lw=2, label='Thin Haze'),
        Line2D([0], [0], color=DENSITY_COLOR["moderate"], lw=2, label='Moderate Haze'),
        Line2D([0], [0], color=DENSITY_COLOR["thick"], lw=2, label='Thick Haze'),
    ]
    leg1 = ax.legend(handles=color_handles, title='Haze Density', loc='lower left',
                     fontsize=6.8, title_fontsize=7.2, frameon=True, framealpha=0.9, edgecolor='#cccccc')
    ax.add_artist(leg1)

    # 图例2：线型代表数据集
    style_handles = [
        Line2D([0], [0], color='#444444', lw=1.5, ls="--", label='SateHaze1K (Syn)'),
        Line2D([0], [0], color='#444444', lw=1.5, ls="-", label='RRSHID (Real)'),
    ]
    leg2 = ax.legend(handles=style_handles, title='Dataset Style', loc='upper right',
                     fontsize=6.8, title_fontsize=7.2, frameon=True, framealpha=0.9, edgecolor='#cccccc')
    ax.add_artist(leg2)

    plt.tight_layout()
    save(fig, "fig2_a_syn_vs_real")


# ===================================================================
# Fig 2 (b): Cross-dataset under thick haze + fitted curve + 三线表
# ===================================================================
def make_fig2b():
    style()
    fig, ax = plt.subplots(figsize=(4.8, 3.2))

    # 1. 绘制四条 thick 数据线
    plot_order = ["RSHD-thick", "SateHaze1K-thick", "CUHK-CR2", "RRSHID-thick"]
    for n in plot_order:
        r, d = load(n)
        ax.plot(r, d * 1e3, color=COLOR[n], lw=1.5, ls="-", zorder=3)

    # 2. 绘制 Pooled 拟合虚线
    r_plot = np.linspace(0, 1, 200)
    fit_curve = POOL_A * np.tanh(POOL_K * (POOL_R0 - r_plot)) * 1e3
    ax.plot(r_plot, fit_curve, color="black", lw=1.5, ls="--", zorder=4)

    axes_base(ax)
    ax.set_ylim(-2.25, 2.45)

    # 3. 绘制三线表
    table_data = [
        ["RSHD", "1.699", "0.485"],
        ["SateHaze1K", "1.726", "0.489"],
        ["CUHK-CR2", "2.152", "0.527"],
        ["RRSHID", "2.591", "0.493"],
        ["Pooled", "2.208", "0.495"]
    ]
    col_labels = ["Dataset", "$k$", "$r_0$"]
    table_ax = ax.table(cellText=table_data, colLabels=col_labels,
                        cellLoc='center', loc='lower left',
                        bbox=[0.02, 0.02, 0.45, 0.30])
    table_ax.auto_set_font_size(False)
    table_ax.set_fontsize(5.8)

    for (row, col), cell in table_ax.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor('white')
        cell.PAD = 0.05
        if row == 0:
            cell.visible_edges = 'TB'
            cell.set_linewidth(0.8)
        elif row == len(table_data):
            cell.visible_edges = 'B'
            cell.set_linewidth(0.8)

    # 4. 手动构建图例句柄，强制绘制明显的长线条，并加入完整的后缀
    legend_handles = [
        Line2D([0], [0], color=COLOR["RSHD-thick"], lw=2.0, label=SHORT["RSHD-thick"]),
        Line2D([0], [0], color=COLOR["SateHaze1K-thick"], lw=2.0, label=SHORT["SateHaze1K-thick"] + " (Syn)"),
        Line2D([0], [0], color=COLOR["CUHK-CR2"], lw=2.0, label=SHORT["CUHK-CR2"]),
        Line2D([0], [0], color=COLOR["RRSHID-thick"], lw=2.0, label=SHORT["RRSHID-thick"] + " (Real)"),
        Line2D([0], [0], color="black", lw=2.0, ls="--", label='Pooled fit')
    ]

    # 添加带长线条的图例
    leg = ax.legend(handles=legend_handles, title='Dataset Style', loc='upper right',
                    fontsize=6.5, title_fontsize=7.0, frameon=True, framealpha=0.9,
                    edgecolor='#cccccc', labelspacing=0.35, handlelength=2.5)
    ax.add_artist(leg)

    plt.tight_layout()
    save(fig, "fig2_b_cross_dataset")


if __name__ == "__main__":
    make_fig2a()
    make_fig2b()