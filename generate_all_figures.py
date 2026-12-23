"""
Automated publication-grade figure generator for FedSAPS.

Generates all experimental figures (Figures 2 through 14) directly from the saved
8-batch JSON results in `./results/`, ensuring full consistency between figures and tables.

Outputs both vector PDF and 600 DPI PNG into `./figures/`.
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]
METHODS = ["FedAvg", "FairCS", "Oort", "PoC", "FedCW", "FedSAPS"]
DISPLAY_NAMES = {
    "FedAvg": "FedAvg",
    "FairCS": "FairCS",
    "Oort": "Oort",
    "PoC": "PoC",
    "FedCW": "FedCW",
    "FedSAPS": "FedSAPS (Ours)",
}
COLORS = {
    "FedAvg": "#4C78A8",
    "FairCS": "#F58518",
    "Oort": "#54A24B",
    "PoC": "#B279A2",
    "FedCW": "#72B7B2",
    "FedSAPS": "#E45756",
}
MARKERS = {
    "FedAvg": "o",
    "FairCS": "s",
    "Oort": "^",
    "PoC": "D",
    "FedCW": "v",
    "FedSAPS": "P",
}
HATCHES = {
    "FedAvg": "//",
    "FairCS": "\\\\",
    "Oort": "xx",
    "PoC": "..",
    "FedCW": "++",
    "FedSAPS": "--",
}

ABL_METHODS = [
    "FedSAPS",
    "FedSAPS_fixed_weight",
    "FedSAPS_wo_reliability",
    "FedSAPS_wo_fairness",
    "FedSAPS_wo_quality",
]
ABL_LABELS = {
    "FedSAPS": "FedSAPS (Full)",
    "FedSAPS_fixed_weight": "Fixed Weight",
    "FedSAPS_wo_reliability": "w/o Reliability",
    "FedSAPS_wo_fairness": "w/o Fairness",
    "FedSAPS_wo_quality": "w/o Data Quality",
}
ABL_COLORS = {
    "FedSAPS": "#E45756",
    "FedSAPS_fixed_weight": "#4C78A8",
    "FedSAPS_wo_reliability": "#54A24B",
    "FedSAPS_wo_fairness": "#F58518",
    "FedSAPS_wo_quality": "#B279A2",
}

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def ema_smooth(y: np.ndarray, alpha: float = 0.20) -> np.ndarray:
    """Exponential moving average for visual clarity (matches manuscript Section 5.1)."""
    out = np.empty_like(y, dtype=np.float64)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
    return out


def load_seed_curves(paths: List[Path], key: str, smooth: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    curves = []
    rounds = None
    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        r = np.asarray(d["history"]["round"], dtype=np.float64)
        v = np.asarray(d["history"][key], dtype=np.float64)
        if smooth:
            v = ema_smooth(v, alpha=0.20)
        curves.append(v)
        rounds = r
    arr = np.vstack(curves)
    return rounds, np.mean(arr, axis=0), np.std(arr, axis=0, ddof=1)


def save_fig(fig: plt.Figure, stem: str):
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {pdf_path.name} & {png_path.name}")


# =========================================================================
# Figs 2, 3, 4, 5, 13: Main multi-alpha accuracy / loss curves (3 seeds)
# =========================================================================
def plot_main_curves(folder: str, ds_title: str, metric_key: str, ylabel: str, stem: str):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3), sharey=False)
    alphas = [0.1, 0.3, 1.0]
    sublabels = ["(a) $\\alpha = 0.1$", "(b) $\\alpha = 0.3$", "(c) $\\alpha = 1.0$"]

    for ax, alpha, sub in zip(axes, alphas, sublabels):
        for m in METHODS:
            paths = [RES_DIR / folder / f"alpha_{alpha}" / f"seed_{s}" / m / "summary.json" for s in SEEDS]
            r, mean_v, std_v = load_seed_curves(paths, metric_key, smooth=True)
            lw = 2.4 if m == "FedSAPS" else 1.7
            zorder = 10 if m == "FedSAPS" else 3
            ax.plot(
                r, mean_v, label=DISPLAY_NAMES[m], color=COLORS[m],
                linewidth=lw, marker=MARKERS[m], markevery=max(1, len(r) // 8),
                markersize=4.5, zorder=zorder,
            )
            ax.fill_between(r, mean_v - std_v, mean_v + std_v, color=COLORS[m], alpha=0.12, zorder=zorder - 1)

        ax.set_title(f"{ds_title} — {sub}", pad=8)
        ax.set_xlabel("Communication Round")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
        ncol=6, frameon=True, fancybox=True, columnspacing=1.2,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, stem)


# =========================================================================
# Fig 6: Extended Ablation Study (2 datasets x 3 scenarios: a=0.3, a=0.1, drop=0.4)
# =========================================================================
def plot_ablation():
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.0))
    datasets = [("FashionMNIST", "Fashion-MNIST"), ("CIFAR10", "CIFAR-10")]
    scenarios = [
        ("a03_clean", "$\\alpha=0.3$ (Clean)"),
        ("a01_clean", "$\\alpha=0.1$ (Strong Non-IID)"),
        ("a03_drop04", "$\\alpha=0.3$ (Dropout $p=0.4$)"),
    ]
    sub_idx = 0
    letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    for row, (ds_key, ds_name) in enumerate(datasets):
        for col, (sc_key, sc_title) in enumerate(scenarios):
            ax = axes[row, col]
            for m in ABL_METHODS:
                paths = [RES_DIR / "B2_ablation" / ds_key / sc_key / f"seed_{s}" / m / "summary.json" for s in SEEDS]
                r, mean_v, std_v = load_seed_curves(paths, "test_acc", smooth=True)
                lw = 2.4 if m == "FedSAPS" else 1.6
                z = 10 if m == "FedSAPS" else 3
                ax.plot(r, mean_v, label=ABL_LABELS[m], color=ABL_COLORS[m], linewidth=lw, zorder=z)
                ax.fill_between(r, mean_v - std_v, mean_v + std_v, color=ABL_COLORS[m], alpha=0.10, zorder=z - 1)
            ax.set_title(f"{letters[sub_idx]} {ds_name}: {sc_title}", fontsize=11.5)
            ax.set_xlabel("Communication Round")
            ax.set_ylabel("Test Accuracy (%)")
            ax.grid(True, linestyle="--", alpha=0.35)
            sub_idx += 1

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
        ncol=5, frameon=True, fancybox=True,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    save_fig(fig, "fig6_ablation")


# =========================================================================
# Figs 7 & 8: Fairness Analysis (Gini + Jain + CDF + Pareto Trade-off, 100% synced with Table 2)
# =========================================================================
def plot_fairness(folder: str, ds_title: str, stem: str, alpha: float = 0.3):
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.5))
    ginis_m, ginis_s = [], []
    jains_m, jains_s = [], []
    accs_m, accs_s = [], []
    cdfs = {}

    for m in METHODS:
        g_vals, j_vals, a_vals, all_counts = [], [], [], []
        for s in SEEDS:
            d = json.loads((RES_DIR / folder / f"alpha_{alpha}" / f"seed_{s}" / m / "summary.json").read_text(encoding="utf-8"))
            g_vals.append(d["metrics"]["gini"])
            j_vals.append(d["metrics"]["jain"])
            a_vals.append(d["metrics"]["best_acc"])
            all_counts.append(np.sort(np.asarray(d["select_counts"], dtype=np.float64)))
        ginis_m.append(np.mean(g_vals))
        ginis_s.append(np.std(g_vals, ddof=1))
        jains_m.append(np.mean(j_vals))
        jains_s.append(np.std(j_vals, ddof=1))
        accs_m.append(np.mean(a_vals))
        accs_s.append(np.std(a_vals, ddof=1))
        # Mean sorted selection count across 3 seeds for smooth empirical CDF
        cdfs[m] = np.mean(np.vstack(all_counts), axis=0)

    x = np.arange(len(METHODS))
    short_names = [DISPLAY_NAMES[m] for m in METHODS]
    bar_colors = [COLORS[m] for m in METHODS]
    bar_hatches = [HATCHES[m] for m in METHODS]

    # (a) Gini
    bars = axes[0].bar(x, ginis_m, yerr=ginis_s, capsize=3.5, color=bar_colors, width=0.64, edgecolor="black", linewidth=0.7)
    for b, h in zip(bars, bar_hatches):
        b.set_hatch(h)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, rotation=28, ha="right", fontsize=9.5)
    axes[0].set_ylabel("Gini Coefficient ($\\downarrow$ fairer)")
    axes[0].set_title(f"(a) {ds_title}: Gini Coefficient")
    axes[0].set_ylim(0, max(ginis_m) * 1.25)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # (b) Jain's Index
    bars = axes[1].bar(x, jains_m, yerr=jains_s, capsize=3.5, color=bar_colors, width=0.64, edgecolor="black", linewidth=0.7)
    for b, h in zip(bars, bar_hatches):
        b.set_hatch(h)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, rotation=28, ha="right", fontsize=9.5)
    axes[1].set_ylabel("Jain's Fairness Index ($\\uparrow$ fairer)")
    axes[1].set_title(f"(b) {ds_title}: Jain's Index")
    axes[1].set_ylim(0, 1.08)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # (c) Selection-count CDF
    for m in METHODS:
        sc = cdfs[m]
        cdf_y = np.arange(1, len(sc) + 1) / len(sc)
        lw = 2.4 if m == "FedSAPS" else 1.7
        axes[2].plot(sc, cdf_y, label=DISPLAY_NAMES[m], color=COLORS[m], marker=MARKERS[m], markevery=12, markersize=4.5, linewidth=lw)
    axes[2].set_xlabel("Client Selection Count")
    axes[2].set_ylabel("Empirical CDF")
    axes[2].set_title(f"(c) {ds_title}: Selection-Count CDF")
    axes[2].set_ylim(0, 1.03)
    axes[2].grid(True, linestyle="--", alpha=0.35)
    axes[2].legend(loc="lower right", fontsize=8.5, frameon=True)

    # (d) Accuracy vs. Fairness Trade-off
    custom_offsets = {
        "FedAvg": (7, -11, "left"),
        "FairCS": (7, 5, "left"),
        "Oort": (-6, -13, "right"),
        "PoC": (-8, -11, "right"),
        "FedCW": (7, 5, "left"),
        "FedSAPS": (-6, 8, "right"),
    }
    for i, m in enumerate(METHODS):
        axes[3].errorbar(
            ginis_m[i], accs_m[i], xerr=ginis_s[i], yerr=accs_s[i],
            fmt=MARKERS[m], color=COLORS[m], markersize=9 if m == "FedSAPS" else 7,
            capsize=3, elinewidth=1.3, label=DISPLAY_NAMES[m], zorder=10 if m == "FedSAPS" else 4,
        )
        ox, oy, ha = custom_offsets[m]
        axes[3].annotate(
            DISPLAY_NAMES[m].replace(" (Ours)", ""),
            (ginis_m[i], accs_m[i]),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.8,
            fontweight="bold" if m == "FedSAPS" else "normal",
            ha=ha,
            color=COLORS[m],
        )
    axes[3].set_xlabel("Gini Coefficient ($\\leftarrow$ fairer)")
    axes[3].set_ylabel("Best Test Accuracy (%) ($\\uparrow$ better)")
    axes[3].set_title(f"(d) {ds_title}: Accuracy–Fairness Trade-off")
    axes[3].grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    save_fig(fig, stem)


# =========================================================================
# Figs 9 & 10: Heterogeneous Beta(2,5) Dropout Robustness (FairCS fixed!)
# =========================================================================
def plot_dropout():
    # Fig 9: 2x2 curves for drop in {0.2, 0.4, 0.6, 0.8}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    drops = [0.2, 0.4, 0.6, 0.8]
    letters = ["(a)", "(b)", "(c)", "(d)"]

    for ax, dr, let in zip(axes.flat, drops, letters):
        for m in METHODS:
            paths = [RES_DIR / "B3_dropout" / "FashionMNIST" / f"drop_{dr}" / f"seed_{s}" / m / "summary.json" for s in SEEDS]
            r, mean_v, std_v = load_seed_curves(paths, "test_acc", smooth=True)
            lw = 2.4 if m == "FedSAPS" else 1.65
            z = 10 if m == "FedSAPS" else 3
            ax.plot(r, mean_v, label=DISPLAY_NAMES[m], color=COLORS[m], marker=MARKERS[m], markevery=12, markersize=4.5, linewidth=lw, zorder=z)
            ax.fill_between(r, mean_v - std_v, mean_v + std_v, color=COLORS[m], alpha=0.11, zorder=z - 1)
        ax.set_title(f"{let} Mean Drop Rate $\\bar{{p}}_{{\\mathrm{{drop}}}} = {dr}$")
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("Test Accuracy (%)")
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=6, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    save_fig(fig, "fig9_dropout_curves")

    # Fig 10: Final (Last-5) & Best Test Accuracy vs drop rate (0.0 from A1 + 0.2..0.8 from B3)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    all_drops = [0.0, 0.2, 0.4, 0.6, 0.8]

    for ax, mkey, title_txt, ylab in [
        (axes[0], "final_acc_last5", "(a) Final Test Accuracy (Last-5 Mean)", "Final Test Accuracy (%)"),
        (axes[1], "best_acc", "(b) Best Test Accuracy", "Best Test Accuracy (%)"),
    ]:
        for m in METHODS:
            means, stds = [], []
            for dr in all_drops:
                vals = []
                for s in SEEDS:
                    if dr == 0.0:
                        p = RES_DIR / "A1_fmnist_main" / "alpha_0.3" / f"seed_{s}" / m / "summary.json"
                    else:
                        p = RES_DIR / "B3_dropout" / "FashionMNIST" / f"drop_{dr}" / f"seed_{s}" / m / "summary.json"
                    vals.append(json.loads(p.read_text(encoding="utf-8"))["metrics"][mkey])
                means.append(np.mean(vals))
                stds.append(np.std(vals, ddof=1))
            lw = 2.5 if m == "FedSAPS" else 1.7
            ax.errorbar(
                all_drops, means, yerr=stds, label=DISPLAY_NAMES[m],
                color=COLORS[m], marker=MARKERS[m], markersize=6.5,
                linewidth=lw, capsize=3.5, zorder=10 if m == "FedSAPS" else 3,
            )
        ax.set_title(title_txt)
        ax.set_xlabel("Mean Client Dropout Rate $\\bar{p}_{\\mathrm{drop}}$")
        ax.set_ylabel(ylab)
        ax.set_xticks(all_drops)
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=6, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig10_dropout_summary")


# =========================================================================
# Fig 11: Temperature tau Sensitivity (Dual-axis Accuracy & Gini, Theorem 1)
# =========================================================================
def plot_tau_sensitivity():
    taus = [0.1, 0.3, 0.5, 0.8, 1.0, 2.0]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    for ax, (ds_key, ds_name, let) in zip(
        axes, [("FashionMNIST", "Fashion-MNIST", "(a)"), ("CIFAR10", "CIFAR-10", "(b)")]
    ):
        l5_m, l5_s, b_m, b_s, g_m, g_s = [], [], [], [], [], []
        for tau in taus:
            l5, b, g = [], [], []
            for s in SEEDS:
                d = json.loads((RES_DIR / "B1_tau_sensitivity" / ds_key / f"tau_{tau}" / f"seed_{s}" / "summary.json").read_text(encoding="utf-8"))["metrics"]
                l5.append(d["final_acc_last5"])
                b.append(d["best_acc"])
                g.append(d["gini"])
            l5_m.append(np.mean(l5)); l5_s.append(np.std(l5, ddof=1))
            b_m.append(np.mean(b)); b_s.append(np.std(b, ddof=1))
            g_m.append(np.mean(g)); g_s.append(np.std(g, ddof=1))

        x = np.arange(len(taus))
        l1 = ax.errorbar(x, l5_m, yerr=l5_s, marker="o", color="#E45756", linewidth=2.3, capsize=3.5, label="Final Acc (Last-5, %)")
        l2 = ax.errorbar(x, b_m, yerr=b_s, marker="s", color="#4C78A8", linewidth=2.0, linestyle="--", capsize=3.5, label="Best Acc (%)")
        ax.axvline(taus.index(0.8), color="#64748b", linestyle=":", linewidth=1.4, label="Selected $\\tau=0.8$")
        ax.set_xticks(x)
        ax.set_xticklabels([str(t) for t in taus])
        ax.set_xlabel("Temperature Parameter $\\tau$")
        ax.set_ylabel("Test Accuracy (%)", color="#1e293b")
        ax.set_title(f"{let} {ds_name}: Sensitivity to $\\tau$ ($\\alpha=0.3$)")
        ax.grid(True, linestyle="--", alpha=0.35)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        l3 = ax2.errorbar(x, g_m, yerr=g_s, marker="^", color="#54A24B", linewidth=2.1, linestyle="-.", capsize=3.5, label="Gini Coefficient ($\\downarrow$ fairer)")
        ax2.set_ylabel("Gini Coefficient", color="#2d6a2e")
        ax2.tick_params(axis="y", colors="#2d6a2e")
        ax2.set_ylim(0, 0.95)
        if ds_key == "FashionMNIST":
            shared_handles = [l1, l2, l3]
            shared_labels = [l.get_label() for l in shared_handles]

    fig.legend(
        shared_handles, shared_labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
        ncol=3, frameon=True, fancybox=True,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig11_tau_sensitivity")


# =========================================================================
# Fig 12: System Heterogeneity (Accuracy vs. Simulated Wall-Clock Time)
# =========================================================================
def plot_system_hetero():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    for ax, (ds_key, ds_name, let) in zip(
        axes, [("FashionMNIST", "Fashion-MNIST", "(a)"), ("CIFAR10", "CIFAR-10", "(b)")]
    ):
        for m in METHODS:
            times_list, accs_list = [], []
            for s in SEEDS:
                d = json.loads((RES_DIR / "B4_system_hetero" / ds_key / f"seed_{s}" / m / "summary.json").read_text(encoding="utf-8"))
                times_list.append(np.asarray(d["history"]["cum_wall_time"], dtype=np.float64))
                accs_list.append(ema_smooth(np.asarray(d["history"]["test_acc"], dtype=np.float64), alpha=0.20))
            mean_t = np.mean(np.vstack(times_list), axis=0)
            mean_a = np.mean(np.vstack(accs_list), axis=0)
            std_a = np.std(np.vstack(accs_list), axis=0, ddof=1)
            lw = 2.4 if m == "FedSAPS" else 1.7
            z = 10 if m == "FedSAPS" else 3
            ax.plot(mean_t, mean_a, label=DISPLAY_NAMES[m], color=COLORS[m], marker=MARKERS[m], markevery=max(1, len(mean_t) // 8), markersize=4.5, linewidth=lw, zorder=z)
            ax.fill_between(mean_t, mean_a - std_a, mean_a + std_a, color=COLORS[m], alpha=0.11, zorder=z - 1)
        ax.set_title(f"{let} {ds_name}: System Heterogeneity ($\\alpha=0.3$)")
        ax.set_xlabel("Simulated Wall-Clock Time (s)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=6, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig12_system_hetero")


# =========================================================================
# Fig 14: Scalability N=200, K=20 (Curves + Fairness Trade-off)
# =========================================================================
def plot_scalability_200():
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    for ax, (ds_key, ds_name, let) in zip(
        axes[:2], [("FashionMNIST", "Fashion-MNIST", "(a)"), ("CIFAR10", "CIFAR-10", "(b)")]
    ):
        for m in METHODS:
            paths = [RES_DIR / "C2_scalability_200" / ds_key / f"seed_{s}" / m / "summary.json" for s in SEEDS]
            r, mean_v, std_v = load_seed_curves(paths, "test_acc", smooth=True)
            lw = 2.4 if m == "FedSAPS" else 1.7
            z = 10 if m == "FedSAPS" else 3
            ax.plot(r, mean_v, label=DISPLAY_NAMES[m], color=COLORS[m], marker=MARKERS[m], markevery=max(1, len(r) // 8), markersize=4.5, linewidth=lw, zorder=z)
            ax.fill_between(r, mean_v - std_v, mean_v + std_v, color=COLORS[m], alpha=0.11, zorder=z - 1)
        ax.set_title(f"{let} {ds_name} ($N=200, K=20$)")
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("Test Accuracy (%)")
        ax.grid(True, linestyle="--", alpha=0.35)

    # (c) Gini comparison at N=200 across both datasets
    x = np.arange(len(METHODS))
    w = 0.36
    g_fm, g_fm_s, g_cf, g_cf_s = [], [], [], []
    for m in METHODS:
        vf = [json.loads((RES_DIR / "C2_scalability_200" / "FashionMNIST" / f"seed_{s}" / m / "summary.json").read_text(encoding="utf-8"))["metrics"]["gini"] for s in SEEDS]
        vc = [json.loads((RES_DIR / "C2_scalability_200" / "CIFAR10" / f"seed_{s}" / m / "summary.json").read_text(encoding="utf-8"))["metrics"]["gini"] for s in SEEDS]
        g_fm.append(np.mean(vf)); g_fm_s.append(np.std(vf, ddof=1))
        g_cf.append(np.mean(vc)); g_cf_s.append(np.std(vc, ddof=1))

    axes[2].bar(x - w / 2, g_fm, w, yerr=g_fm_s, capsize=3, label="Fashion-MNIST", color="#4C78A8", edgecolor="black", linewidth=0.6)
    axes[2].bar(x + w / 2, g_cf, w, yerr=g_cf_s, capsize=3, label="CIFAR-10", color="#E45756", edgecolor="black", linewidth=0.6, hatch="//")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([DISPLAY_NAMES[m].replace(" (Ours)", "") for m in METHODS], rotation=28, ha="right", fontsize=9.5)
    axes[2].set_ylabel("Gini Coefficient ($\\downarrow$ fairer)")
    axes[2].set_title("(c) Fairness at Scale ($N=200$)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(loc="upper left", fontsize=9, frameon=True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=6, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig14_scalability_200")


def main():
    print("=== Generating All Revision Figures (Fig 2 - Fig 14; Fig 1 skipped) ===")
    plot_main_curves("A1_fmnist_main", "Fashion-MNIST", "test_acc", "Test Accuracy (%)", "fig2_fmnist_accuracy")
    plot_main_curves("A2_cifar10_main", "CIFAR-10", "test_acc", "Test Accuracy (%)", "fig3_cifar10_accuracy")
    plot_main_curves("A1_fmnist_main", "Fashion-MNIST", "test_loss", "Test Cross-Entropy Loss", "fig4_fmnist_loss")
    plot_main_curves("A2_cifar10_main", "CIFAR-10", "test_loss", "Test Cross-Entropy Loss", "fig5_cifar10_loss")
    plot_ablation()
    plot_fairness("A1_fmnist_main", "Fashion-MNIST", "fig7_fairness_fmnist", alpha=0.3)
    plot_fairness("A2_cifar10_main", "CIFAR-10", "fig8_fairness_cifar10", alpha=0.3)
    plot_dropout()
    plot_tau_sensitivity()
    plot_system_hetero()
    plot_main_curves("C1_svhn_main", "SVHN", "test_acc", "Test Accuracy (%)", "fig13_svhn_accuracy")
    plot_scalability_200()
    print(f"\nAll figures successfully saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
