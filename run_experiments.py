"""
Master batch runner for FedSAPS revision experiments.

Supports automatic checkpoint/resume (skips runs with existing summary.json),
real-time ETA logging, and configurable GPU worker parallelism.

Usage:
  python run_experiments.py --batch A1 --workers 3
  python run_experiments.py --batch A2 --workers 2
  python run_experiments.py --batch B1 --workers 2
  python run_experiments.py --batch B2 --workers 2
  python run_experiments.py --batch B3 --workers 3
  python run_experiments.py --batch B4 --workers 2
  python run_experiments.py --batch C1 --workers 2
  python run_experiments.py --batch C2 --workers 2
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import torch

from simulator import run_single_experiment


SEEDS = [42, 123, 2026]
MAIN_METHODS = ["FedAvg", "FairCS", "Oort", "PoC", "FedCW", "FedSAPS"]
ABLATION_METHODS = [
    "FedSAPS",
    "FedSAPS_fixed_weight",
    "FedSAPS_wo_reliability",
    "FedSAPS_wo_fairness",
    "FedSAPS_wo_quality",
]
RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"


def _run_job(job: Dict):
    res = run_single_experiment(**job["kwargs"], verbose=False)
    return job["label"], res["metrics"]


def build_jobs(batch: str) -> List[Dict]:
    b = batch.upper()
    jobs: List[Dict] = []

    if b == "A1":
        # Fashion-MNIST main experiments: 6 methods x 3 alphas x 3 seeds x 100 rounds
        for alpha in [0.1, 0.3, 1.0]:
            for seed in SEEDS:
                for method in MAIN_METHODS:
                    save_dir = RESULTS_ROOT / "A1_fmnist_main" / f"alpha_{alpha}" / f"seed_{seed}" / method
                    jobs.append(
                        {
                            "label": f"A1|FMNIST|a={alpha}|s={seed}|{method}",
                            "kwargs": dict(
                                dataset_name="FashionMNIST",
                                method=method,
                                alpha=alpha,
                                seed=seed,
                                num_clients=100,
                                clients_per_round=10,
                                num_rounds=100,
                                tau=0.8,
                                drop_rate=0.0,
                                target_acc=80.0,
                                save_dir=str(save_dir),
                            ),
                        }
                    )

    elif b == "A2":
        # CIFAR-10 main experiments (extended to 200 rounds): 6 methods x 3 alphas x 3 seeds
        for alpha in [0.1, 0.3, 1.0]:
            for seed in SEEDS:
                for method in MAIN_METHODS:
                    save_dir = RESULTS_ROOT / "A2_cifar10_main" / f"alpha_{alpha}" / f"seed_{seed}" / method
                    jobs.append(
                        {
                            "label": f"A2|CIFAR10|a={alpha}|s={seed}|{method}",
                            "kwargs": dict(
                                dataset_name="CIFAR10",
                                method=method,
                                alpha=alpha,
                                seed=seed,
                                num_clients=100,
                                clients_per_round=10,
                                num_rounds=200,
                                tau=0.8,
                                drop_rate=0.0,
                                target_acc=45.0,
                                save_dir=str(save_dir),
                            ),
                        }
                    )

    elif b == "B1":
        # Temperature tau sensitivity: 6 values x 2 datasets (alpha=0.3) x 3 seeds
        for ds, rounds, target in [("FashionMNIST", 100, 80.0), ("CIFAR10", 150, 45.0)]:
            for tau in [0.1, 0.3, 0.5, 0.8, 1.0, 2.0]:
                for seed in SEEDS:
                    save_dir = RESULTS_ROOT / "B1_tau_sensitivity" / ds / f"tau_{tau}" / f"seed_{seed}"
                    jobs.append(
                        {
                            "label": f"B1|{ds}|tau={tau}|s={seed}",
                            "kwargs": dict(
                                dataset_name=ds,
                                method="FedSAPS",
                                alpha=0.3,
                                seed=seed,
                                num_clients=100,
                                clients_per_round=10,
                                num_rounds=rounds,
                                tau=tau,
                                drop_rate=0.0,
                                target_acc=target,
                                save_dir=str(save_dir),
                            ),
                        }
                    )

    elif b == "B2":
        # Extended ablations: alpha=0.3, alpha=0.1, and alpha=0.3+drop=0.4 across FMNIST & CIFAR-10
        scenarios = [
            ("a03_clean", 0.3, 0.0),
            ("a01_clean", 0.1, 0.0),
            ("a03_drop04", 0.3, 0.4),
        ]
        for ds, rounds, target in [("FashionMNIST", 100, 80.0), ("CIFAR10", 150, 45.0)]:
            for sc_name, alpha, drop in scenarios:
                for seed in SEEDS:
                    for method in ABLATION_METHODS:
                        save_dir = RESULTS_ROOT / "B2_ablation" / ds / sc_name / f"seed_{seed}" / method
                        jobs.append(
                            {
                                "label": f"B2|{ds}|{sc_name}|s={seed}|{method}",
                                "kwargs": dict(
                                    dataset_name=ds,
                                    method=method,
                                    alpha=alpha,
                                    seed=seed,
                                    num_clients=100,
                                    clients_per_round=10,
                                    num_rounds=rounds,
                                    tau=0.8,
                                    drop_rate=drop,
                                    target_acc=target,
                                    save_dir=str(save_dir),
                                ),
                            }
                        )

    elif b == "B3":
        # Heterogeneous Beta(2,5) dropout robustness: drop in {0.2, 0.4, 0.6, 0.8} on FMNIST (0.0 from A1)
        for drop in [0.2, 0.4, 0.6, 0.8]:
            for seed in SEEDS:
                for method in MAIN_METHODS:
                    save_dir = RESULTS_ROOT / "B3_dropout" / "FashionMNIST" / f"drop_{drop}" / f"seed_{seed}" / method
                    jobs.append(
                        {
                            "label": f"B3|FMNIST|drop={drop}|s={seed}|{method}",
                            "kwargs": dict(
                                dataset_name="FashionMNIST",
                                method=method,
                                alpha=0.3,
                                seed=seed,
                                num_clients=100,
                                clients_per_round=10,
                                num_rounds=100,
                                tau=0.8,
                                drop_rate=drop,
                                target_acc=80.0,
                                save_dir=str(save_dir),
                            ),
                        }
                    )

    elif b == "B4":
        # System heterogeneity (log-normal compute & bandwidth + deadline)
        for ds, rounds, target in [("FashionMNIST", 100, 80.0), ("CIFAR10", 150, 45.0)]:
            for seed in SEEDS:
                for method in MAIN_METHODS:
                    save_dir = RESULTS_ROOT / "B4_system_hetero" / ds / f"seed_{seed}" / method
                    jobs.append(
                        {
                            "label": f"B4|{ds}|sys_hetero|s={seed}|{method}",
                            "kwargs": dict(
                                dataset_name=ds,
                                method=method,
                                alpha=0.3,
                                seed=seed,
                                num_clients=100,
                                clients_per_round=10,
                                num_rounds=rounds,
                                tau=0.8,
                                drop_rate=0.0,
                                system_hetero=True,
                                system_deadline_quantile=0.75,
                                target_acc=target,
                                save_dir=str(save_dir),
                            ),
                        }
                    )

    elif b == "C1":
        # 3rd dataset: SVHN (100 rounds, 3 alphas, 3 seeds, 6 methods)
        for alpha in [0.1, 0.3, 1.0]:
            for seed in SEEDS:
                for method in MAIN_METHODS:
                    save_dir = RESULTS_ROOT / "C1_svhn_main" / f"alpha_{alpha}" / f"seed_{seed}" / method
                    jobs.append(
                        {
                            "label": f"C1|SVHN|a={alpha}|s={seed}|{method}",
                            "kwargs": dict(
                                dataset_name="SVHN",
                                method=method,
                                alpha=alpha,
                                seed=seed,
                                num_clients=100,
                                clients_per_round=10,
                                num_rounds=100,
                                tau=0.8,
                                drop_rate=0.0,
                                target_acc=75.0,
                                save_dir=str(save_dir),
                            ),
                        }
                    )

    elif b == "C2":
        # Scalability: N=200 clients, K=20 per round (alpha=0.3)
        for ds, rounds, target in [("FashionMNIST", 100, 80.0), ("CIFAR10", 150, 45.0)]:
            for seed in SEEDS:
                for method in MAIN_METHODS:
                    save_dir = RESULTS_ROOT / "C2_scalability_200" / ds / f"seed_{seed}" / method
                    jobs.append(
                        {
                            "label": f"C2|{ds}|N200|s={seed}|{method}",
                            "kwargs": dict(
                                dataset_name=ds,
                                method=method,
                                alpha=0.3,
                                seed=seed,
                                num_clients=200,
                                clients_per_round=20,
                                num_rounds=rounds,
                                tau=0.8,
                                drop_rate=0.0,
                                target_acc=target,
                                save_dir=str(save_dir),
                            ),
                        }
                    )
    else:
        raise ValueError(f"Unknown batch: {batch}")

    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=str, required=True, help="A1, A2, B1, B2, B3, B4, C1, C2")
    parser.add_argument("--workers", type=int, default=3, help="Number of parallel GPU workers")
    args = parser.parse_args()

    jobs = build_jobs(args.batch)
    pending = [j for j in jobs if not (Path(j["kwargs"]["save_dir"]) / "summary.json").exists()]
    already_done = len(jobs) - len(pending)

    print(
        f"=== Batch {args.batch.upper()} | CUDA={torch.cuda.is_available()} | "
        f"Total={len(jobs)} | Cached={already_done} | ToRun={len(pending)} | Workers={args.workers} ===",
        flush=True,
    )

    if not pending:
        print("All jobs in this batch are already completed!", flush=True)
        return

    t0 = time.time()
    completed_now = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_job, j) for j in pending]
        for fut in as_completed(futs):
            label, m = fut.result()
            completed_now += 1
            elapsed = time.time() - t0
            eta_min = (elapsed / completed_now) * (len(pending) - completed_now) / 60.0
            r2t = str(m["rounds_to_target"]) if m["rounds_to_target"] is not None else "--"
            print(
                f"[{already_done + completed_now:02d}/{len(jobs):02d}] {label:36s} | "
                f"Last5={m['final_acc_last5']:6.2f}% | Best={m['best_acc']:6.2f}% | "
                f"Loss={m['final_loss_last5']:.4f} | R2T={r2t:>4s} | "
                f"Gini={m['gini']:.3f} Jain={m['jain']:.3f} | ETA={eta_min:5.1f}m",
                flush=True,
            )

    total_min = (time.time() - t0) / 60.0
    print(f"\n=== Batch {args.batch.upper()} FINISHED in {total_min:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
