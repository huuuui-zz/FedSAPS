"""
Fast GPU-accelerated synchronous Federated Learning simulator for FedSAPS.

Supports:
  - Deterministic seeding across methods (shared data split, init weights, dropout & system profiles)
  - Beta(2,5) heterogeneous per-client dropout modeling
  - Log-normal system heterogeneity (compute speed + bandwidth -> round wall-clock time & timeout deadline)
  - Exact fairness metrics (Gini, Jain's index, CDF selection counts) computed from the same run logs
  - Resume-safe JSON + CSV output
"""
import copy
import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from models import (
    MobileNetV2Light,
    clone_state_dict,
    count_model_bytes,
    evaluate_global,
    state_dict_l2_distance,
    train_local,
)
from datasets import build_federated_dataloaders, DEFAULT_DATA_ROOT
from strategies import build_strategy


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_gini(counts: np.ndarray) -> float:
    x = np.asarray(counts, dtype=np.float64)
    n = len(x)
    total = float(np.sum(x))
    if n == 0 or total <= 0:
        return 0.0
    xs = np.sort(x)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * idx - n - 1.0) * xs) / (n * total))


def compute_jain(counts: np.ndarray) -> float:
    x = np.asarray(counts, dtype=np.float64)
    denom = len(x) * float(np.sum(x * x))
    if len(x) == 0 or denom <= 0:
        return 0.0
    return float((np.sum(x) ** 2) / denom)


def build_heterogeneous_drop_rates(
    num_clients: int, mean_drop_rate: float, seed: int
) -> np.ndarray:
    """
    Heterogeneous per-client dropout probability drawn from normalized Beta(2, 5),
    clipped to [0, 0.95], with population mean ~= mean_drop_rate.
    """
    mean_drop_rate = float(mean_drop_rate)
    if mean_drop_rate <= 0.0:
        return np.zeros(num_clients, dtype=np.float64)
    rng = np.random.default_rng(seed + 777)
    raw = rng.beta(2.0, 5.0, size=num_clients)
    raw = raw / max(float(np.mean(raw)), 1e-12)
    return np.clip(mean_drop_rate * raw, 0.0, 0.95)


def build_system_profile(
    num_clients: int,
    client_sizes: np.ndarray,
    model_bytes: int,
    seed: int,
    heterogeneous: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Build per-client simulated compute time per sample and uplink bandwidth (bytes/sec).
    When heterogeneous=True, mimics realistic cross-device compute/bandwidth diversity
    (log-normal speed & bandwidth variation -> stragglers exceeding round deadline).
    """
    rng = np.random.default_rng(seed + 999)
    if not heterogeneous:
        comp_speed = np.ones(num_clients, dtype=np.float64) * 500.0  # samples/sec
        bandwidth = np.ones(num_clients, dtype=np.float64) * 5e6     # 5 MB/s
    else:
        # Log-normal device speed (5x-15x spread between fast & slow edge devices)
        comp_speed = np.clip(rng.lognormal(mean=np.log(400.0), sigma=0.75, size=num_clients), 40.0, 3000.0)
        # Log-normal wireless uplink bandwidth (0.3 MB/s to 20 MB/s)
        bandwidth = np.clip(rng.lognormal(mean=np.log(3.0e6), sigma=0.80, size=num_clients), 2.5e5, 2.5e7)

    base_comp_time = client_sizes / comp_speed
    base_comm_time = (2.0 * model_bytes) / bandwidth  # download + upload
    base_total_time = base_comp_time + base_comm_time
    return {
        "comp_speed": comp_speed,
        "bandwidth": bandwidth,
        "base_total_time": base_total_time,
    }


def aggregate_models(
    global_model: torch.nn.Module,
    client_states: List[dict],
    weights: np.ndarray,
) -> None:
    """Weighted FedAvg aggregation preserving integer BatchNorm buffers safely."""
    if not client_states:
        return
    new_sd = {}
    keys = client_states[0].keys()
    for k in keys:
        t0 = client_states[0][k]
        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for sd, w in zip(client_states, weights):
                acc.add_(sd[k].float(), alpha=float(w))
            new_sd[k] = acc.to(t0.dtype)
        else:
            # e.g., BatchNorm num_batches_tracked
            new_sd[k] = t0.clone()
    global_model.load_state_dict(new_sd, strict=True)


def run_single_experiment(
    dataset_name: str,
    method: str,
    alpha: float,
    seed: int,
    num_clients: int = 100,
    clients_per_round: int = 10,
    num_rounds: int = 100,
    local_epochs: int = 1,
    batch_size: int = 32,
    lr: float = 0.01,
    momentum: float = 0.9,
    tau: float = 0.8,
    drop_rate: float = 0.0,
    system_hetero: bool = False,
    system_deadline_quantile: float = 0.75,
    target_acc: Optional[float] = None,
    save_dir: Optional[str] = None,
    data_bundle: Optional[Dict] = None,
    init_state_dict: Optional[dict] = None,
    data_root: str = DEFAULT_DATA_ROOT,
    verbose: bool = True,
) -> Dict:
    """Execute one complete FL simulation run and optionally save JSON/CSV artifacts."""
    if save_dir is not None:
        summary_path = Path(save_dir) / "summary.json"
        if summary_path.exists():
            if verbose:
                print(f"[Skip existing] {summary_path}")
            return json.loads(summary_path.read_text(encoding="utf-8"))

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    if data_bundle is None:
        data_bundle = build_federated_dataloaders(
            dataset_name=dataset_name,
            num_clients=num_clients,
            alpha=alpha,
            batch_size=batch_size,
            seed=seed,
            data_root=data_root,
            device=device,
        )

    set_all_seeds(seed)
    global_model = MobileNetV2Light(
        in_channels=data_bundle["in_channels"],
        num_classes=data_bundle["num_classes"],
    ).to(device)
    if init_state_dict is not None:
        global_model.load_state_dict(copy.deepcopy(init_state_dict), strict=True)
    else:
        init_state_dict = clone_state_dict(global_model)

    model_bytes = count_model_bytes(global_model)
    drop_rates = build_heterogeneous_drop_rates(num_clients, drop_rate, seed=seed)
    sys_prof = build_system_profile(
        num_clients,
        data_bundle["client_sizes"],
        model_bytes,
        seed=seed,
        heterogeneous=system_hetero,
    )
    deadline = (
        float(np.quantile(sys_prof["base_total_time"], system_deadline_quantile))
        if system_hetero
        else None
    )

    strategy = build_strategy(
        method=method,
        num_clients=num_clients,
        clients_per_round=clients_per_round,
        total_rounds=num_rounds,
        client_sizes=data_bundle["client_sizes"],
        client_qualities=data_bundle["client_qualities"],
        seed=seed + 101,
        tau=tau,
        deadline=deadline,
    )

    rng_env = np.random.default_rng(seed + 202)
    shuffle_gen = torch.Generator(device=device).manual_seed(seed + 303)
    local_model = MobileNetV2Light(
        in_channels=data_bundle["in_channels"],
        num_classes=data_bundle["num_classes"],
    ).to(device)

    history = {
        "round": [],
        "test_acc": [],
        "test_loss": [],
        "cum_wall_time": [],
        "round_wall_time": [],
        "num_succeeded": [],
        "num_failed": [],
    }

    cum_wall_time = 0.0
    total_model_comm_bytes = 0
    rounds_to_target = None

    if target_acc is None:
        key = dataset_name.lower().replace("-", "")
        target_acc = 80.0 if "fashion" in key else (45.0 if "cifar" in key else 80.0)

    for r in range(1, num_rounds + 1):
        selected = strategy.select_clients(r)
        global_sd = clone_state_dict(global_model)

        succeeded: List[int] = []
        failed: List[int] = []
        client_states: List[dict] = []
        client_losses: Dict[int, float] = {}
        client_durations: Dict[int, float] = {}
        client_dists: Dict[int, float] = {}

        round_times = []
        for cid in selected:
            # 1) Stochastic client dropout
            if drop_rate > 0.0 and rng_env.random() < drop_rates[cid]:
                failed.append(cid)
                continue

            # 2) Simulated device execution + comm duration (with +/-15% jitter)
            jitter = float(rng_env.uniform(0.85, 1.15)) if system_hetero else 1.0
            dur = float(sys_prof["base_total_time"][cid]) * jitter
            client_durations[cid] = dur

            if system_hetero and deadline is not None and dur > deadline:
                # Straggler timed out past synchronous aggregation deadline
                failed.append(cid)
                round_times.append(deadline)
                continue

            round_times.append(dur)
            local_model.load_state_dict(global_sd, strict=True)
            train_loss = train_local(
                local_model,
                data_bundle["x_train"],
                data_bundle["y_train"],
                data_bundle["client_idx_tensors"][cid],
                batch_size=batch_size,
                lr=lr,
                momentum=momentum,
                epochs=local_epochs,
                generator=shuffle_gen,
            )
            local_sd = clone_state_dict(local_model)
            dist = state_dict_l2_distance(local_sd, global_sd) if method == "FedCW" else 0.0

            succeeded.append(cid)
            client_states.append(local_sd)
            client_losses[cid] = float(train_loss)
            client_dists[cid] = float(dist)
            total_model_comm_bytes += 2 * model_bytes

        # Aggregate succeeded clients
        if succeeded:
            agg_w = strategy.aggregation_weights(succeeded, client_dists)
            aggregate_models(global_model, client_states, agg_w)

        strategy.on_round_end(
            round_idx=r,
            selected=selected,
            succeeded=succeeded,
            failed=failed,
            client_losses=client_losses,
            client_durations=client_durations,
            client_model_dists=client_dists,
        )

        # Round wall-clock time: max duration of active clients (capped by deadline if hetero)
        if round_times:
            r_time = float(max(round_times))
        else:
            r_time = float(deadline if deadline is not None else 1.0)
        cum_wall_time += r_time

        test_loss, test_acc = evaluate_global(
            global_model, data_bundle["x_test"], data_bundle["y_test"]
        )
        if rounds_to_target is None and test_acc >= target_acc:
            rounds_to_target = r

        history["round"].append(r)
        history["test_acc"].append(round(test_acc, 4))
        history["test_loss"].append(round(test_loss, 6))
        history["cum_wall_time"].append(round(cum_wall_time, 4))
        history["round_wall_time"].append(round(r_time, 4))
        history["num_succeeded"].append(len(succeeded))
        history["num_failed"].append(len(failed))

    accs = np.array(history["test_acc"], dtype=np.float64)
    losses = np.array(history["test_loss"], dtype=np.float64)
    last_k = min(5, len(accs))

    summary = {
        "config": {
            "dataset": dataset_name,
            "method": method,
            "alpha": alpha,
            "seed": seed,
            "num_clients": num_clients,
            "clients_per_round": clients_per_round,
            "num_rounds": num_rounds,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "momentum": momentum,
            "tau": tau,
            "drop_rate": drop_rate,
            "system_hetero": system_hetero,
            "deadline": deadline,
            "target_acc": target_acc,
        },
        "metrics": {
            "final_acc_last1": float(accs[-1]),
            "final_acc_last5": float(np.mean(accs[-last_k:])),
            "best_acc": float(np.max(accs)),
            "final_loss_last5": float(np.mean(losses[-last_k:])),
            "rounds_to_target": rounds_to_target,
            "gini": round(compute_gini(strategy.select_counts), 6),
            "jain": round(compute_jain(strategy.select_counts), 6),
            "total_wall_time_sim": round(cum_wall_time, 3),
            "total_model_comm_bytes": int(total_model_comm_bytes),
            "extra_comm_bytes": int(strategy.extra_comm_bytes_total),
            "extra_comm_ratio_pct": round(
                100.0 * strategy.extra_comm_bytes_total / max(total_model_comm_bytes, 1), 6
            ),
            "elapsed_real_sec": round(time.time() - t_start, 2),
        },
        "select_counts": strategy.select_counts.tolist(),
        "history": history,
    }

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        with (out / "round_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(list(history.keys()))
            for i in range(len(history["round"])):
                writer.writerow([history[k][i] for k in history.keys()])

    if verbose:
        m = summary["metrics"]
        print(
            f"[{dataset_name} a={alpha} s={seed} drop={drop_rate} sys={system_hetero}] "
            f"{method:18s} | Last5={m['final_acc_last5']:6.2f}% | Best={m['best_acc']:6.2f}% | "
            f"Loss={m['final_loss_last5']:.4f} | R2T={str(m['rounds_to_target']):>4s} | "
            f"Gini={m['gini']:.3f} Jain={m['jain']:.3f} | {m['elapsed_real_sec']:.1f}s"
        )
    return summary
