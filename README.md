# FedSAPS: Stage-Aware Probabilistic Client Selection for Heterogeneous Federated Learning

Official PyTorch implementation for the paper:

> **FedSAPS: Stage-Aware Probabilistic Client Selection for Heterogeneous Federated Learning**  
> Tao Wan, Haijie Zhu, Weichuan Liao, Nan Jiang, Xin Xie  
> *East China Jiaotong University*  
> (*International Journal of Intelligent Systems*, Wiley)

---

## Overview

**FedSAPS** is a lightweight ($O(N)$ server-side complexity) stage-aware probabilistic client selection framework for heterogeneous cross-device federated learning. It jointly evaluates clients along three complementary dimensions:

1. **Fairness / Learning Demand ($L_i$):** Staleness-relaxed local training loss ($\lambda_s = 0.15$) piggybacked by selected clients (zero polling of unselected clients).
2. **Bounded Reliability ($R_i \in [0, 1]$):** Asymmetric long-term reputation initialized at $R_i^0 = 1.0$ ($\delta_+ = +0.05$, $\delta_- = -0.35$) that avoids selection-count bias under zero dropout while rapidly down-weighting chronic dropouts and deadline stragglers.
3. **Local Data Quality ($Q_i$):** Permutation-invariant class distribution indicator ($\mathrm{PCDI}_i$) and dataset scale computed strictly locally on each client (single 4-byte scalar uploaded once at registration).

Cosine-annealed dynamic weights ($\alpha_t: 0.10 \to 0.40$, $\gamma_t: 0.75 \to 0.35$, $\beta_t: 0.15 \to 0.25$) shift priority from early data-quality-driven convergence to late-stage fairness and reliability, combined with entropy-regularized Softmax probabilistic sampling without replacement ($\tau = 0.8$).

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
└── experiments/
    ├── models.py                 # Lightweight MobileNetV2 & sample-averaged evaluation
    ├── datasets.py               # Fashion-MNIST / CIFAR-10 / SVHN & Dirichlet non-IID split
    ├── strategies.py             # FedAvg, PoC, Oort, FairCS, FedCW, FedSAPS + 4 ablations
    ├── simulator.py              # Multi-seed FL simulator (dropout & system heterogeneity)
    ├── run_experiments.py        # Batch runner with resume support and multi-worker GPU execution
    ├── run_all.py                # End-to-end pipeline for all 8 batches (432 runs)
    ├── summarize_batch.py        # Multi-seed mean ± std & paired t-test aggregation
    ├── generate_all_figures.py   # Reproduces Figures 2–14 directly from saved JSON logs
    └── generate_latex_tables.py  # Reproduces Tables 2–5 directly from saved JSON logs
```

---

## Environment Setup

Tested with Python 3.10 and PyTorch 2.0.0 (CUDA 11.8) on an NVIDIA RTX 4060 (8 GB VRAM).

```bash
conda create -n fedsaps python=3.10 -y
conda activate fedsaps
pip install -r requirements.txt
```

Datasets (`Fashion-MNIST`, `CIFAR-10`, `SVHN`) are automatically downloaded into `./data/` via `torchvision` on first run.

---

## Reproducing Paper Results

All experiments use three fixed random seeds (`42, 123, 2026`) with shared data partitions, initial model weights, and dropout/latency profiles across all methods. Every script supports automatic resume (completed runs with `summary.json` are skipped).

### 1. Run Individual Batches

```bash
# Main multi-seed benchmarks (Table 2, Figures 2–5, 7–8, 13)
python experiments/run_experiments.py --batch A1 --workers 3   # Fashion-MNIST (100r, α ∈ {0.1, 0.3, 1.0})
python experiments/run_experiments.py --batch A2 --workers 2   # CIFAR-10 (200r, α ∈ {0.1, 0.3, 1.0})
python experiments/run_experiments.py --batch C1 --workers 2   # SVHN (100r, α ∈ {0.1, 0.3, 1.0})

# Extended ablation study (Table 3, Figure 6)
python experiments/run_experiments.py --batch B2 --workers 2   # α=0.3 clean, α=0.1 clean, α=0.3 drop=0.4

# Heterogeneous Beta(2,5) client dropout robustness (Table 4, Figures 9–10)
python experiments/run_experiments.py --batch B3 --workers 3   # mean drop ∈ {0.2, 0.4, 0.6, 0.8}

# Temperature τ sensitivity (Figure 11)
python experiments/run_experiments.py --batch B1 --workers 2   # τ ∈ {0.1, 0.3, 0.5, 0.8, 1.0, 2.0}

# System heterogeneity & large-scale N=200 scalability (Table 5, Figures 12, 14)
python experiments/run_experiments.py --batch B4 --workers 2   # Log-normal compute/bandwidth + deadline
python experiments/run_experiments.py --batch C2 --workers 2   # N=200, K=20
```

### 2. Run Full End-to-End Pipeline (All 8 Batches, 432 Runs)

```bash
python experiments/run_all.py
```

### 3. Generate Figures and LaTeX Tables

```bash
python experiments/generate_all_figures.py   # Saves PDF & 600 DPI PNG to ./figures/
python experiments/generate_latex_tables.py  # Saves Tables 2–5 to ./overleaf_tables.tex
```

---

## Citation

If you find this code useful in your research, please cite:

```bibtex
@article{wan2026fedsaps,
  author  = {Wan, Tao and Zhu, Haijie and Liao, Weichuan and Jiang, Nan and Xie, Xin},
  title   = {{FedSAPS}: Stage-Aware Probabilistic Client Selection for Heterogeneous Federated Learning},
  journal = {International Journal of Intelligent Systems},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
