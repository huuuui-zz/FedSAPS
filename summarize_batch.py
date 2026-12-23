"""Statistical aggregation & paired significance testing for all FedSAPS revision batches."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import stats


RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"
MAIN_METHODS = ["FedAvg", "FairCS", "Oort", "PoC", "FedCW", "FedSAPS"]
ABLATION_METHODS = [
    "FedSAPS",
    "FedSAPS_fixed_weight",
    "FedSAPS_wo_reliability",
    "FedSAPS_wo_fairness",
    "FedSAPS_wo_quality",
]
SEEDS = [42, 123, 2026]


def fmt_ms(vals, decimals=2):
    arr = np.asarray(vals, dtype=np.float64)
    std = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
    return f"{np.mean(arr):.{decimals}f} ± {std:.{decimals}f}"


def _load_metrics(paths):
    out = []
    for p in paths:
        if p.exists():
            out.append(json.loads(p.read_text(encoding="utf-8"))["metrics"])
    return out


def summarize_main(folder_name: str, dataset_label: str):
    base = RESULTS_ROOT / folder_name
    out_summary = {}
    lines = [f"# {dataset_label} Main Results (Mean ± Std over {len(SEEDS)} seeds)\n"]
    lines.append("| α | Method | Final Acc (Last5, %) | Best Acc (%) | Final Loss | R2T | Gini | Jain | p-val vs FedSAPS (Last5 / Best) |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for alpha in [0.1, 0.3, 1.0]:
        alpha_dir = base / f"alpha_{alpha}"
        if not alpha_dir.exists():
            continue
        method_data = {
            m: _load_metrics([alpha_dir / f"seed_{s}" / m / "summary.json" for s in SEEDS])
            for m in MAIN_METHODS
        }
        method_data = {k: v for k, v in method_data.items() if v}
        if "FedSAPS" not in method_data:
            continue

        saps_l5 = [r["final_acc_last5"] for r in method_data["FedSAPS"]]
        saps_best = [r["best_acc"] for r in method_data["FedSAPS"]]

        out_summary[str(alpha)] = {}
        for m in MAIN_METHODS:
            if m not in method_data:
                continue
            recs = method_data[m]
            l5 = [r["final_acc_last5"] for r in recs]
            best = [r["best_acc"] for r in recs]
            loss = [r["final_loss_last5"] for r in recs]
            r2t_vals = [r["rounds_to_target"] for r in recs if r["rounds_to_target"] is not None]
            gini = [r["gini"] for r in recs]
            jain = [r["jain"] for r in recs]

            r2t_str = (
                fmt_ms(r2t_vals, 1)
                if len(r2t_vals) == len(recs)
                else (f"– ({len(r2t_vals)}/{len(recs)})" if r2t_vals else "–")
            )
            if m == "FedSAPS" or len(l5) < 2 or len(saps_l5) != len(l5):
                p_str = "ref" if m == "FedSAPS" else "n/a"
            else:
                _, p_l5 = stats.ttest_rel(saps_l5, l5)
                _, p_b = stats.ttest_rel(saps_best, best)
                p_str = f"{p_l5:.4f} / {p_b:.4f}"

            lines.append(
                f"| {alpha} | **{m}** | {fmt_ms(l5)} | {fmt_ms(best)} | {fmt_ms(loss, 3)} | {r2t_str} | {fmt_ms(gini, 3)} | {fmt_ms(jain, 3)} | {p_str} |"
            )
            out_summary[str(alpha)][m] = {
                "n_seeds": len(recs),
                "final_acc_last5_mean": float(np.mean(l5)),
                "final_acc_last5_std": float(np.std(l5, ddof=1) if len(l5) > 1 else 0.0),
                "best_acc_mean": float(np.mean(best)),
                "best_acc_std": float(np.std(best, ddof=1) if len(best) > 1 else 0.0),
                "final_loss_mean": float(np.mean(loss)),
                "final_loss_std": float(np.std(loss, ddof=1) if len(loss) > 1 else 0.0),
                "r2t_reached": len(r2t_vals),
                "r2t_mean": float(np.mean(r2t_vals)) if r2t_vals else None,
                "gini_mean": float(np.mean(gini)),
                "gini_std": float(np.std(gini, ddof=1) if len(gini) > 1 else 0.0),
                "jain_mean": float(np.mean(jain)),
                "jain_std": float(np.std(jain, ddof=1) if len(jain) > 1 else 0.0),
            }

    md_text = "\n".join(lines) + "\n"
    (base / "summary_table.md").write_text(md_text, encoding="utf-8")
    (base / "summary_table.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(md_text)


def summarize_b1():
    base = RESULTS_ROOT / "B1_tau_sensitivity"
    out = {}
    lines = ["# Batch B1: Temperature τ Sensitivity (α=0.3, 3 seeds)\n"]
    lines.append("| Dataset | τ | Final Acc (Last5, %) | Best Acc (%) | Final Loss | R2T | Gini | Jain |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds in ["FashionMNIST", "CIFAR10"]:
        out[ds] = {}
        for tau in [0.1, 0.3, 0.5, 0.8, 1.0, 2.0]:
            recs = _load_metrics([base / ds / f"tau_{tau}" / f"seed_{s}" / "summary.json" for s in SEEDS])
            if not recs:
                continue
            l5 = [r["final_acc_last5"] for r in recs]
            best = [r["best_acc"] for r in recs]
            loss = [r["final_loss_last5"] for r in recs]
            r2t = [r["rounds_to_target"] for r in recs if r["rounds_to_target"] is not None]
            gini = [r["gini"] for r in recs]
            jain = [r["jain"] for r in recs]
            r2t_str = fmt_ms(r2t, 1) if len(r2t) == len(recs) else (f"– ({len(r2t)}/{len(recs)})" if r2t else "–")
            lines.append(f"| {ds} | {tau} | {fmt_ms(l5)} | {fmt_ms(best)} | {fmt_ms(loss, 3)} | {r2t_str} | {fmt_ms(gini, 3)} | {fmt_ms(jain, 3)} |")
            out[ds][str(tau)] = {
                "last5_mean": float(np.mean(l5)), "last5_std": float(np.std(l5, ddof=1) if len(l5) > 1 else 0.0),
                "best_mean": float(np.mean(best)), "best_std": float(np.std(best, ddof=1) if len(best) > 1 else 0.0),
                "gini_mean": float(np.mean(gini)), "jain_mean": float(np.mean(jain)),
            }
    (base / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (base / "summary_table.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(lines))


def summarize_b2():
    base = RESULTS_ROOT / "B2_ablation"
    out = {}
    lines = ["# Batch B2: Extended Ablation Study (3 seeds)\n"]
    lines.append("| Dataset | Scenario | Variant | Final Acc (Last5, %) | Best Acc (%) | Final Loss | R2T | Gini |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for ds in ["FashionMNIST", "CIFAR10"]:
        out[ds] = {}
        for sc in ["a03_clean", "a01_clean", "a03_drop04"]:
            out[ds][sc] = {}
            for m in ABLATION_METHODS:
                recs = _load_metrics([base / ds / sc / f"seed_{s}" / m / "summary.json" for s in SEEDS])
                if not recs:
                    continue
                l5 = [r["final_acc_last5"] for r in recs]
                best = [r["best_acc"] for r in recs]
                loss = [r["final_loss_last5"] for r in recs]
                r2t = [r["rounds_to_target"] for r in recs if r["rounds_to_target"] is not None]
                gini = [r["gini"] for r in recs]
                r2t_str = fmt_ms(r2t, 1) if len(r2t) == len(recs) else (f"– ({len(r2t)}/{len(recs)})" if r2t else "–")
                lines.append(f"| {ds} | {sc} | **{m}** | {fmt_ms(l5)} | {fmt_ms(best)} | {fmt_ms(loss, 3)} | {r2t_str} | {fmt_ms(gini, 3)} |")
                out[ds][sc][m] = {
                    "last5_mean": float(np.mean(l5)), "last5_std": float(np.std(l5, ddof=1) if len(l5) > 1 else 0.0),
                    "best_mean": float(np.mean(best)), "best_std": float(np.std(best, ddof=1) if len(best) > 1 else 0.0),
                }
    (base / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (base / "summary_table.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(lines))


def summarize_b3():
    base = RESULTS_ROOT / "B3_dropout" / "FashionMNIST"
    out = {}
    lines = ["# Batch B3: Heterogeneous Beta(2,5) Dropout Robustness (Fashion-MNIST, α=0.3, 3 seeds)\n"]
    lines.append("| Drop Rate | Method | Final Acc (Last5, %) | Best Acc (%) | Final Loss | R2T | Gini |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
    for drop in [0.2, 0.4, 0.6, 0.8]:
        out[str(drop)] = {}
        for m in MAIN_METHODS:
            recs = _load_metrics([base / f"drop_{drop}" / f"seed_{s}" / m / "summary.json" for s in SEEDS])
            if not recs:
                continue
            l5 = [r["final_acc_last5"] for r in recs]
            best = [r["best_acc"] for r in recs]
            loss = [r["final_loss_last5"] for r in recs]
            r2t = [r["rounds_to_target"] for r in recs if r["rounds_to_target"] is not None]
            gini = [r["gini"] for r in recs]
            r2t_str = fmt_ms(r2t, 1) if len(r2t) == len(recs) else (f"– ({len(r2t)}/{len(recs)})" if r2t else "–")
            lines.append(f"| {drop} | **{m}** | {fmt_ms(l5)} | {fmt_ms(best)} | {fmt_ms(loss, 3)} | {r2t_str} | {fmt_ms(gini, 3)} |")
            out[str(drop)][m] = {
                "last5_mean": float(np.mean(l5)), "last5_std": float(np.std(l5, ddof=1) if len(l5) > 1 else 0.0),
                "best_mean": float(np.mean(best)), "best_std": float(np.std(best, ddof=1) if len(best) > 1 else 0.0),
            }
    (RESULTS_ROOT / "B3_dropout" / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS_ROOT / "B3_dropout" / "summary_table.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(lines))


def summarize_b4_or_c2(folder_name: str, title: str):
    base = RESULTS_ROOT / folder_name
    out = {}
    lines = [f"# {title} (α=0.3, 3 seeds)\n"]
    lines.append("| Dataset | Method | Final Acc (Last5, %) | Best Acc (%) | Final Loss | R2T | Sim Wall-Time (s) | Gini | Jain |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds in ["FashionMNIST", "CIFAR10"]:
        out[ds] = {}
        for m in MAIN_METHODS:
            recs = _load_metrics([base / ds / f"seed_{s}" / m / "summary.json" for s in SEEDS])
            if not recs:
                continue
            l5 = [r["final_acc_last5"] for r in recs]
            best = [r["best_acc"] for r in recs]
            loss = [r["final_loss_last5"] for r in recs]
            r2t = [r["rounds_to_target"] for r in recs if r["rounds_to_target"] is not None]
            wt = [r["total_wall_time_sim"] for r in recs]
            gini = [r["gini"] for r in recs]
            jain = [r["jain"] for r in recs]
            r2t_str = fmt_ms(r2t, 1) if len(r2t) == len(recs) else (f"– ({len(r2t)}/{len(recs)})" if r2t else "–")
            lines.append(f"| {ds} | **{m}** | {fmt_ms(l5)} | {fmt_ms(best)} | {fmt_ms(loss, 3)} | {r2t_str} | {fmt_ms(wt, 1)} | {fmt_ms(gini, 3)} | {fmt_ms(jain, 3)} |")
            out[ds][m] = {
                "last5_mean": float(np.mean(l5)), "last5_std": float(np.std(l5, ddof=1) if len(l5) > 1 else 0.0),
                "best_mean": float(np.mean(best)), "best_std": float(np.std(best, ddof=1) if len(best) > 1 else 0.0),
                "wall_time_mean": float(np.mean(wt)),
                "gini_mean": float(np.mean(gini)), "jain_mean": float(np.mean(jain)),
            }
    (base / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (base / "summary_table.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=str, required=True)
    args = parser.parse_args()
    b = args.batch.upper()
    if b == "A1":
        summarize_main("A1_fmnist_main", "Fashion-MNIST (100 Rounds)")
    elif b == "A2":
        summarize_main("A2_cifar10_main", "CIFAR-10 (200 Rounds)")
    elif b == "C1":
        summarize_main("C1_svhn_main", "SVHN (100 Rounds)")
    elif b == "B1":
        summarize_b1()
    elif b == "B2":
        summarize_b2()
    elif b == "B3":
        summarize_b3()
    elif b == "B4":
        summarize_b4_or_c2("B4_system_hetero", "Batch B4: System Heterogeneity (Log-normal Compute & Bandwidth + Deadline)")
    elif b == "C2":
        summarize_b4_or_c2("C2_scalability_200", "Batch C2: Scalability (N=200 Clients, K=20 per Round)")
    else:
        raise ValueError(f"Unknown batch: {b}")
