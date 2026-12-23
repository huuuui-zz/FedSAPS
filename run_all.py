"""
End-to-end sequential orchestrator for all 8 FedSAPS experiment batches (432 runs).

Order: A1 -> A2 -> B3 -> B1 -> B4 -> B2 -> C1 -> C2
- Automatically selects VRAM-safe worker counts (workers=3 for FMNIST-only batches, workers=2 for CIFAR-10/SVHN/mixed).
- Pre-seeds identical cached Fashion-MNIST FedSAPS runs from A1/B3 into B1/B2 to avoid duplicate compute.
- Automatically runs statistical summarization after every completed batch.
- Fully resume-safe across restarts.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REV_DIR = EXP_DIR.parent
RES_DIR = REV_DIR / "results"
PY = sys.executable

BATCH_PLAN = [
    ("A1", 3),  # Fashion-MNIST 100 rounds (54 runs)
    ("A2", 2),  # CIFAR-10 200 rounds (54 runs)
    ("B3", 3),  # Fashion-MNIST Beta(2,5) heterogeneous dropout (72 runs)
    ("B1", 2),  # Temperature tau sensitivity (36 runs, 3 cached from A1)
    ("B4", 2),  # System heterogeneity (36 runs)
    ("B2", 2),  # Extended ablations (90 runs, 9 cached from A1/B3)
    ("C1", 2),  # 3rd dataset SVHN (54 runs)
    ("C2", 2),  # Scalability N=200, K=20 (36 runs)
]


def _copy_if_missing(src_dir: Path, dst_dir: Path) -> bool:
    src_json = src_dir / "summary.json"
    dst_json = dst_dir / "summary.json"
    if src_json.exists() and not dst_json.exists():
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fname in ["summary.json", "round_metrics.csv"]:
            if (src_dir / fname).exists():
                shutil.copy2(src_dir / fname, dst_dir / fname)
        return True
    return False


def preseed_identical_runs():
    """Copy exact identical Fashion-MNIST FedSAPS runs from A1/B3 into B1/B2 to avoid duplicate GPU compute."""
    copied = 0
    for s in [42, 123, 2026]:
        # A1 FMNIST a=0.3 FedSAPS (tau=0.8, 100r) == B1 FMNIST tau=0.8 == B2 FMNIST a03_clean FedSAPS
        src_a03 = RES_DIR / "A1_fmnist_main" / "alpha_0.3" / f"seed_{s}" / "FedSAPS"
        if _copy_if_missing(src_a03, RES_DIR / "B1_tau_sensitivity" / "FashionMNIST" / "tau_0.8" / f"seed_{s}"):
            copied += 1
        if _copy_if_missing(src_a03, RES_DIR / "B2_ablation" / "FashionMNIST" / "a03_clean" / f"seed_{s}" / "FedSAPS"):
            copied += 1

        # A1 FMNIST a=0.1 FedSAPS == B2 FMNIST a01_clean FedSAPS
        src_a01 = RES_DIR / "A1_fmnist_main" / "alpha_0.1" / f"seed_{s}" / "FedSAPS"
        if _copy_if_missing(src_a01, RES_DIR / "B2_ablation" / "FashionMNIST" / "a01_clean" / f"seed_{s}" / "FedSAPS"):
            copied += 1

        # B3 FMNIST drop=0.4 FedSAPS == B2 FMNIST a03_drop04 FedSAPS
        src_d04 = RES_DIR / "B3_dropout" / "FashionMNIST" / "drop_0.4" / f"seed_{s}" / "FedSAPS"
        if _copy_if_missing(src_d04, RES_DIR / "B2_ablation" / "FashionMNIST" / "a03_drop04" / f"seed_{s}" / "FedSAPS"):
            copied += 1
    if copied > 0:
        print(f"[Preseed] Reused {copied} exact identical cached runs.", flush=True)


def run_step(cmd):
    print(f"\n>>> EXEC: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {cmd}")


def main():
    t_all = time.time()
    print("=== FedSAPS Full GPU Benchmark Pipeline (A1 -> A2 -> B3 -> B1 -> B4 -> B2 -> C1 -> C2) ===", flush=True)

    for batch, workers in BATCH_PLAN:
        preseed_identical_runs()
        t_b = time.time()
        print(f"\n{'='*72}\n[PIPELINE] Starting Batch {batch} (workers={workers})\n{'='*72}", flush=True)
        run_step([PY, "-u", str(EXP_DIR / "run_experiments.py"), "--batch", batch, "--workers", str(workers)])
        run_step([PY, "-u", str(EXP_DIR / "summarize_batch.py"), "--batch", batch])
        print(f"[PIPELINE] Batch {batch} completed in {(time.time() - t_b)/60.0:.1f} min.", flush=True)

    print(f"\n=== ALL 8 GPU BATCHES COMPLETED in {(time.time() - t_all)/3600.0:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
