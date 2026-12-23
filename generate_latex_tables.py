"""
Generate Overleaf-ready LaTeX tables directly from verified JSON results.
Zero manual copy-paste; guarantees 100% numeric consistency with figures.
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats

BASE_DIR = Path(__file__).resolve().parents[1]
RES_DIR = BASE_DIR / "results"
OUT_TEX = BASE_DIR / "overleaf_tables.tex"

SEEDS = [42, 123, 2026]
METHODS = ["FedAvg", "FairCS", "Oort", "PoC", "FedCW", "FedSAPS"]
ABL_METHODS = [
    ("FedSAPS", "FedSAPS (Full)"),
    ("FedSAPS_fixed_weight", "Fixed Weight"),
    ("FedSAPS_wo_reliability", "w/o Reliability"),
    ("FedSAPS_wo_fairness", "w/o Fairness"),
    ("FedSAPS_wo_quality", "w/o Data Quality"),
]


def load_seed_metrics(paths):
    return [json.loads(p.read_text(encoding="utf-8"))["metrics"] for p in paths if p.exists()]


def pm(vals, dec=2):
    arr = np.asarray(vals, dtype=np.float64)
    sd = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
    return f"{np.mean(arr):.{dec}f} $\\pm$ {sd:.{dec}f}"


def build_table2_main():
    lines = [
        "% ==========================================================================",
        "% TABLE 2: Main Multi-Seed Performance & Fairness Results (3 Datasets)",
        "% Requires Overleaf packages: booktabs, multirow, xcolor",
        "% ==========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Main performance and participation fairness comparison across Fashion-MNIST (100 rounds), CIFAR-10 (200 rounds), and SVHN (100 rounds) under varying Dirichlet heterogeneity $\\alpha$ (mean $\\pm$ std over 3 random seeds). ``--'' indicates that the method fails to reach the target test accuracy (80\\% on Fashion-MNIST, 45\\% on CIFAR-10, 75\\% on SVHN) across all seeds within $T$ rounds. $^{\\dagger}$ denotes statistically significant improvement of FedSAPS over the corresponding baseline on Best Acc ($p < 0.05$, paired $t$-test).}",
        "\\label{tab:main_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "\\textbf{Dataset} & \\textbf{Method} & $\\boldsymbol{\\alpha}$ & \\textbf{Final Acc. (\\%)} & \\textbf{Best Acc. (\\%)} & \\textbf{Final Loss} & \\textbf{Rounds-to-target} & \\textbf{Gini} ($\\downarrow$) & \\textbf{Jain} ($\\uparrow$) \\\\",
        "\\midrule",
    ]

    ds_specs = [
        ("A1_fmnist_main", "Fashion-MNIST"),
        ("A2_cifar10_main", "CIFAR-10"),
        ("C1_svhn_main", "SVHN"),
    ]

    for ds_idx, (folder, ds_label) in enumerate(ds_specs):
        for a_idx, alpha in enumerate([0.1, 0.3, 1.0]):
            mdata = {
                m: load_seed_metrics([RES_DIR / folder / f"alpha_{alpha}" / f"seed_{s}" / m / "summary.json" for s in SEEDS])
                for m in METHODS
            }
            saps_best = [r["best_acc"] for r in mdata["FedSAPS"]]
            for m_idx, m in enumerate(METHODS):
                recs = mdata[m]
                l5 = [r["final_acc_last5"] for r in recs]
                best = [r["best_acc"] for r in recs]
                loss = [r["final_loss_last5"] for r in recs]
                r2t = [r["rounds_to_target"] for r in recs if r["rounds_to_target"] is not None]
                gini = [r["gini"] for r in recs]
                jain = [r["jain"] for r in recs]

                r2t_s = pm(r2t, 1) if len(r2t) == len(recs) else (f"-- ({len(r2t)}/{len(recs)})" if r2t else "--")

                sig_mark = ""
                if m != "FedSAPS":
                    _, p_b = stats.ttest_rel(saps_best, best)
                    if np.mean(saps_best) > np.mean(best) and p_b < 0.05:
                        sig_mark = "$^{\\dagger}$"

                ds_col = f"\\multirow{{18}}{{*}}{{{ds_label}}}" if (a_idx == 0 and m_idx == 0) else ""
                a_col = f"\\multirow{{6}}{{*}}{{{alpha}}}" if m_idx == 0 else ""
                if m == "FedSAPS":
                    row = (
                        f"{ds_col} & \\textbf{{FedSAPS}} & {a_col} & "
                        f"\\textbf{{{pm(l5)}}} & \\textbf{{{pm(best)}}} & \\textbf{{{pm(loss, 3)}}} & "
                        f"\\textbf{{{r2t_s}}} & \\textbf{{{pm(gini, 3)}}} & \\textbf{{{pm(jain, 3)}}} \\\\"
                    )
                else:
                    row = (
                        f"{ds_col} & {m}{sig_mark} & {a_col} & "
                        f"{pm(l5)} & {pm(best)} & {pm(loss, 3)} & "
                        f"{r2t_s} & {pm(gini, 3)} & {pm(jain, 3)} \\\\"
                    )
                lines.append(row)
            if a_idx < 2:
                lines.append("\\cmidrule(lr){2-9}")
        if ds_idx < len(ds_specs) - 1:
            lines.append("\\midrule")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


def build_table3_ablation():
    lines = [
        "% ==========================================================================",
        "% TABLE 3: Extended Multi-Seed Ablation Study (a=0.3, a=0.1, drop=0.4)",
        "% ==========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Extended ablation study of FedSAPS across clean moderate heterogeneity ($\\alpha=0.3$), strong heterogeneity ($\\alpha=0.1$), and heterogeneous dropout ($\\alpha=0.3, \\bar{p}_{\\mathrm{drop}}=0.4$) over 3 random seeds (mean $\\pm$ std). ``--'' denotes failure to reach target accuracy across all seeds.}",
        "\\label{tab:ablation}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lllccccc}",
        "\\toprule",
        "\\textbf{Dataset} & \\textbf{Scenario} & \\textbf{Variant} & \\textbf{Final Acc. (\\%)} & \\textbf{Best Acc. (\\%)} & \\textbf{Final Loss} & \\textbf{Rounds-to-target} & \\textbf{Gini} ($\\downarrow$) \\\\",
        "\\midrule",
    ]

    ds_specs = [("FashionMNIST", "Fashion-MNIST"), ("CIFAR10", "CIFAR-10")]
    sc_specs = [
        ("a03_clean", "$\\alpha=0.3$ (Clean)"),
        ("a01_clean", "$\\alpha=0.1$ (Clean)"),
        ("a03_drop04", "$\\alpha=0.3$ (Drop 0.4)"),
    ]

    for d_i, (ds_key, ds_lbl) in enumerate(ds_specs):
        for s_i, (sc_key, sc_lbl) in enumerate(sc_specs):
            for v_i, (v_key, v_lbl) in enumerate(ABL_METHODS):
                recs = load_seed_metrics([RES_DIR / "B2_ablation" / ds_key / sc_key / f"seed_{s}" / v_key / "summary.json" for s in SEEDS])
                l5 = [r["final_acc_last5"] for r in recs]
                best = [r["best_acc"] for r in recs]
                loss = [r["final_loss_last5"] for r in recs]
                r2t = [r["rounds_to_target"] for r in recs if r["rounds_to_target"] is not None]
                gini = [r["gini"] for r in recs]
                r2t_s = pm(r2t, 1) if len(r2t) == len(recs) else (f"-- ({len(r2t)}/{len(recs)})" if r2t else "--")

                ds_c = f"\\multirow{{15}}{{*}}{{{ds_lbl}}}" if (s_i == 0 and v_i == 0) else ""
                sc_c = f"\\multirow{{5}}{{*}}{{{sc_lbl}}}" if v_i == 0 else ""
                if v_key == "FedSAPS":
                    lines.append(f"{ds_c} & {sc_c} & \\textbf{{{v_lbl}}} & \\textbf{{{pm(l5)}}} & \\textbf{{{pm(best)}}} & \\textbf{{{pm(loss, 3)}}} & \\textbf{{{r2t_s}}} & \\textbf{{{pm(gini, 3)}}} \\\\")
                else:
                    lines.append(f"{ds_c} & {sc_c} & {v_lbl} & {pm(l5)} & {pm(best)} & {pm(loss, 3)} & {r2t_s} & {pm(gini, 3)} \\\\")
            if s_i < 2:
                lines.append("\\cmidrule(lr){2-8}")
        if d_i == 0:
            lines.append("\\midrule")

    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}", ""])
    return "\n".join(lines)


def build_table4_sys_and_scale():
    lines = [
        "% ==========================================================================",
        "% TABLE 4: System Heterogeneity (B4) & Large-Scale N=200 Scalability (C2)",
        "% ==========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Evaluation under system heterogeneity (log-normal compute/bandwidth with 75th-percentile deadline) and large-scale client population ($N=200, K=20$) at $\\alpha=0.3$ (mean $\\pm$ std over 3 seeds).}",
        "\\label{tab:sys_scale}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lllcccccc}",
        "\\toprule",
        "\\textbf{Setting} & \\textbf{Dataset} & \\textbf{Method} & \\textbf{Final Acc. (\\%)} & \\textbf{Best Acc. (\\%)} & \\textbf{Rounds-to-target} & \\textbf{Sim. Wall-Time (s)} & \\textbf{Gini} ($\\downarrow$) & \\textbf{Jain} ($\\uparrow$) \\\\",
        "\\midrule",
    ]
    blocks = [
        ("B4_system_hetero", "System Hetero."),
        ("C2_scalability_200", "Scale ($N=200$)"),
    ]
    for b_i, (folder, b_lbl) in enumerate(blocks):
        for d_i, (ds_key, ds_lbl) in enumerate([("FashionMNIST", "Fashion-MNIST"), ("CIFAR10", "CIFAR-10")]):
            for m_i, m in enumerate(METHODS):
                recs = load_seed_metrics([RES_DIR / folder / ds_key / f"seed_{s}" / m / "summary.json" for s in SEEDS])
                l5 = [r["final_acc_last5"] for r in recs]
                best = [r["best_acc"] for r in recs]
                r2t = [r["rounds_to_target"] for r in recs if r["rounds_to_target"] is not None]
                wt = [r["total_wall_time_sim"] for r in recs]
                gini = [r["gini"] for r in recs]
                jain = [r["jain"] for r in recs]
                r2t_s = pm(r2t, 1) if len(r2t) == len(recs) else (f"-- ({len(r2t)}/{len(recs)})" if r2t else "--")

                b_c = f"\\multirow{{12}}{{*}}{{{b_lbl}}}" if (d_i == 0 and m_i == 0) else ""
                d_c = f"\\multirow{{6}}{{*}}{{{ds_lbl}}}" if m_i == 0 else ""
                if m == "FedSAPS":
                    lines.append(f"{b_c} & {d_c} & \\textbf{{FedSAPS}} & \\textbf{{{pm(l5)}}} & \\textbf{{{pm(best)}}} & \\textbf{{{r2t_s}}} & \\textbf{{{pm(wt, 1)}}} & \\textbf{{{pm(gini, 3)}}} & \\textbf{{{pm(jain, 3)}}} \\\\")
                else:
                    lines.append(f"{b_c} & {d_c} & {m} & {pm(l5)} & {pm(best)} & {r2t_s} & {pm(wt, 1)} & {pm(gini, 3)} & {pm(jain, 3)} \\\\")
            if d_i == 0:
                lines.append("\\cmidrule(lr){2-9}")
        if b_i == 0:
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}", ""])
    return "\n".join(lines)


def build_table5_dropout():
    lines = [
        "% ==========================================================================",
        "% TABLE 5: Heterogeneous Beta(2,5) Dropout Robustness (Fashion-MNIST, a=0.3)",
        "% ==========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Robustness comparison on Fashion-MNIST ($\\alpha=0.3$) under heterogeneous client dropout rates $\\bar{p}_{\\mathrm{drop}} \\in \\{0.2, 0.4, 0.6, 0.8\\}$ drawn from normalized $\\mathrm{Beta}(2,5)$ (mean $\\pm$ std over 3 seeds).}",
        "\\label{tab:dropout}",
        "\\resizebox{0.92\\textwidth}{!}{%",
        "\\begin{tabular}{clccccc}",
        "\\toprule",
        "$\\bar{\\boldsymbol{p}}_{\\mathbf{drop}}$ & \\textbf{Method} & \\textbf{Final Acc. (\\%)} & \\textbf{Best Acc. (\\%)} & \\textbf{Final Loss} & \\textbf{Rounds-to-target} & \\textbf{Gini} ($\\downarrow$) \\\\",
        "\\midrule",
    ]
    for d_i, dr in enumerate([0.2, 0.4, 0.6, 0.8]):
        for m_i, m in enumerate(METHODS):
            recs = load_seed_metrics([RES_DIR / "B3_dropout" / "FashionMNIST" / f"drop_{dr}" / f"seed_{s}" / m / "summary.json" for s in SEEDS])
            l5 = [r["final_acc_last5"] for r in recs]
            best = [r["best_acc"] for r in recs]
            loss = [r["final_loss_last5"] for r in recs]
            r2t = [r["rounds_to_target"] for r in recs if r["rounds_to_target"] is not None]
            gini = [r["gini"] for r in recs]
            r2t_s = pm(r2t, 1) if len(r2t) == len(recs) else (f"-- ({len(r2t)}/{len(recs)})" if r2t else "--")
            dr_c = f"\\multirow{{6}}{{*}}{{{dr}}}" if m_i == 0 else ""
            if m == "FedSAPS":
                lines.append(f"{dr_c} & \\textbf{{FedSAPS}} & \\textbf{{{pm(l5)}}} & \\textbf{{{pm(best)}}} & \\textbf{{{pm(loss, 3)}}} & \\textbf{{{r2t_s}}} & \\textbf{{{pm(gini, 3)}}} \\\\")
            else:
                lines.append(f"{dr_c} & {m} & {pm(l5)} & {pm(best)} & {pm(loss, 3)} & {r2t_s} & {pm(gini, 3)} \\\\")
        if d_i < 3:
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}", ""])
    return "\n".join(lines)


def main():
    content = "\n".join([
        "% Auto-generated Overleaf LaTeX Tables for FedSAPS Major Revision",
        "% Source: 3-seed JSON results in ./results/",
        "",
        build_table2_main(),
        build_table3_ablation(),
        build_table4_sys_and_scale(),
        build_table5_dropout(),
    ])
    OUT_TEX.write_text(content, encoding="utf-8")
    print(f"Generated Overleaf LaTeX tables -> {OUT_TEX}")


if __name__ == "__main__":
    main()
