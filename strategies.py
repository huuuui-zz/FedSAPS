"""
Unified, faithful client selection strategies for FedSAPS revision experiments.

Includes:
  - FedAvg   : Uniform random selection (McMahan et al., AISTATS 2017)
  - PoC      : Power-of-Choice biased high-loss selection (Cho et al., AISTATS 2022)
  - Oort     : Statistical utility + UCB exploration + system duration penalty (Lai et al., OSDI 2021)
  - FairCS   : Lyapunov virtual-queue fairness-aware selection (Shi et al., ICME 2023)
  - FedCW    : Euclidean model-distance adaptive selection & aggregation weights (Wu et al., CMC 2026)
  - FedSAPS  : Proposed stage-aware probabilistic selection (+ 4 clean ablation variants)
"""
from typing import Dict, List, Optional, Tuple
import numpy as np


def _zscore(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    if s < 1e-8:
        return np.zeros_like(x, dtype=np.float64)
    return (x - float(np.mean(x))) / s


def _minmax01(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-8:
        return np.full_like(x, 0.5, dtype=np.float64)
    return (x - lo) / (hi - lo)


class BaseStrategy:
    """Common state and interface for synchronous FL client selection strategies."""

    name: str = "Base"

    def __init__(
        self,
        num_clients: int,
        clients_per_round: int,
        total_rounds: int,
        client_sizes: np.ndarray,
        client_qualities: np.ndarray,
        seed: int = 42,
    ):
        self.num_clients = num_clients
        self.K = clients_per_round
        self.total_rounds = total_rounds
        self.client_sizes = np.asarray(client_sizes, dtype=np.float64)
        self.client_qualities = np.asarray(client_qualities, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

        self.select_counts = np.zeros(num_clients, dtype=np.int64)
        self.success_counts = np.zeros(num_clients, dtype=np.int64)
        self.fail_counts = np.zeros(num_clients, dtype=np.int64)

        # Cached scalar piggybacked metrics (zero extra polling of unselected clients)
        self.observed_loss = np.zeros(num_clients, dtype=bool)
        self.last_losses = np.zeros(num_clients, dtype=np.float64)
        self.last_durations = np.ones(num_clients, dtype=np.float64)
        self.observed_duration = np.zeros(num_clients, dtype=bool)
        self.last_model_dists = np.zeros(num_clients, dtype=np.float64)
        self.observed_dist = np.zeros(num_clients, dtype=bool)

        # Extra scalar bytes uploaded beyond standard model weights
        self.extra_comm_bytes_total = 0

    def _imputed_losses(self, unseen_bonus: float = 0.0) -> np.ndarray:
        """Impute unseen clients with running mean of observed losses (scale-invariant)."""
        if not np.any(self.observed_loss):
            return np.ones(self.num_clients, dtype=np.float64)
        obs_vals = self.last_losses[self.observed_loss]
        fill = float(np.mean(obs_vals)) + unseen_bonus * float(np.std(obs_vals))
        out = self.last_losses.copy()
        out[~self.observed_loss] = fill
        return out

    def select_clients(self, round_idx: int) -> List[int]:
        raise NotImplementedError

    def on_round_end(
        self,
        round_idx: int,
        selected: List[int],
        succeeded: List[int],
        failed: List[int],
        client_losses: Dict[int, float],
        client_durations: Dict[int, float],
        client_model_dists: Dict[int, float],
    ) -> None:
        for cid in selected:
            self.select_counts[cid] += 1
        for cid in succeeded:
            self.success_counts[cid] += 1
            if cid in client_losses:
                self.last_losses[cid] = client_losses[cid]
                self.observed_loss[cid] = True
            if cid in client_durations:
                self.last_durations[cid] = client_durations[cid]
                self.observed_duration[cid] = True
            if cid in client_model_dists:
                self.last_model_dists[cid] = client_model_dists[cid]
                self.observed_dist[cid] = True
        for cid in failed:
            self.fail_counts[cid] += 1

    def aggregation_weights(
        self,
        succeeded: List[int],
        client_model_dists: Dict[int, float],
    ) -> np.ndarray:
        """Default FedAvg aggregation weights proportional to local sample count |D_i|."""
        w = np.array([self.client_sizes[cid] for cid in succeeded], dtype=np.float64)
        s = float(np.sum(w))
        return w / s if s > 0 else np.ones(len(succeeded)) / max(len(succeeded), 1)


class FedAvgStrategy(BaseStrategy):
    name = "FedAvg"

    def select_clients(self, round_idx: int) -> List[int]:
        return self.rng.choice(self.num_clients, size=self.K, replace=False).tolist()


class PoCStrategy(BaseStrategy):
    """
    Power-of-Choice (Cho et al., AISTATS 2022):
    Sample d*K candidates (proportional to sample size or uniform), then pick Top-K HIGHEST loss.
    """

    name = "PoC"

    def __init__(self, *args, candidate_factor: int = 3, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidate_factor = candidate_factor

    def select_clients(self, round_idx: int) -> List[int]:
        pool_size = min(self.candidate_factor * self.K, self.num_clients)
        # Sample candidate set proportional to data fraction (standard PoC)
        p_data = self.client_sizes / np.sum(self.client_sizes)
        candidates = self.rng.choice(
            self.num_clients, size=pool_size, replace=False, p=p_data
        )
        if round_idx == 1 or not np.any(self.observed_loss):
            return self.rng.choice(candidates, size=self.K, replace=False).tolist()

        # Select Top-K clients with HIGHEST local loss (+loss)
        losses = self._imputed_losses(unseen_bonus=0.25)
        cand_losses = losses[candidates]
        # Add tiny tie-breaking noise
        cand_losses = cand_losses + self.rng.normal(0.0, 1e-8, size=len(candidates))
        topk_local = np.argsort(cand_losses)[-self.K :]
        return candidates[topk_local].tolist()

    def on_round_end(self, *args, **kwargs):
        super().on_round_end(*args, **kwargs)
        # 1 scalar loss (4 bytes) piggybacked per succeeded client
        self.extra_comm_bytes_total += 4 * len(kwargs.get("succeeded", args[2] if len(args) > 2 else []))


class OortStrategy(BaseStrategy):
    """
    Oort (Lai et al., OSDI 2021):
    Statistical utility U_i = |D_i| * loss_i * system_penalty(t_i, T_target),
    combined with exploration fraction `explore_eps` over unvisited / under-explored clients
    and Top-utility exploitation with cutoff pacer.
    """

    name = "Oort"

    def __init__(
        self,
        *args,
        explore_eps: float = 0.2,
        system_alpha: float = 2.0,
        deadline: Optional[float] = None,
        cutoff_ratio: float = 0.95,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.explore_eps = explore_eps
        self.system_alpha = system_alpha
        self.deadline = deadline
        self.cutoff_ratio = cutoff_ratio

    def select_clients(self, round_idx: int) -> List[int]:
        if round_idx == 1 or not np.any(self.observed_loss):
            return self.rng.choice(self.num_clients, size=self.K, replace=False).tolist()

        # Statistical utility: positive |D_i| * loss_i
        losses = self._imputed_losses(unseen_bonus=0.0)
        stat_util = self.client_sizes * np.maximum(losses, 1e-6)

        # System duration penalty if deadline or heterogeneous duration is observed
        if self.deadline is not None and np.any(self.observed_duration):
            mean_dur = float(np.mean(self.last_durations[self.observed_duration]))
            durs = np.where(self.observed_duration, self.last_durations, mean_dur)
            sys_factor = np.where(
                durs > self.deadline,
                (self.deadline / np.maximum(durs, 1e-6)) ** self.system_alpha,
                1.0,
            )
            util = stat_util * sys_factor
        else:
            util = stat_util

        # Split into exploitation and exploration slots (Oort core design)
        n_explore = max(1, int(round(self.K * self.explore_eps)))
        n_exploit = self.K - n_explore

        # Exploitation: select from top utility pool (with 0.95 cutoff sampling)
        sorted_idx = np.argsort(util)[::-1]
        cutoff_val = util[sorted_idx[min(n_exploit - 1, len(sorted_idx) - 1)]] * self.cutoff_ratio
        eligible = sorted_idx[util[sorted_idx] >= cutoff_val]
        if len(eligible) < n_exploit:
            eligible = sorted_idx[:n_exploit]
        elig_probs = util[eligible] / np.sum(util[eligible])
        exploit_chosen = self.rng.choice(eligible, size=n_exploit, replace=False, p=elig_probs).tolist()

        # Exploration: prioritize unvisited clients, else least-selected
        remaining = [i for i in range(self.num_clients) if i not in exploit_chosen]
        unvisited = [i for i in remaining if not self.observed_loss[i]]
        if len(unvisited) >= n_explore:
            explore_chosen = self.rng.choice(unvisited, size=n_explore, replace=False).tolist()
        else:
            explore_chosen = list(unvisited)
            need = n_explore - len(explore_chosen)
            others = [i for i in remaining if i not in explore_chosen]
            inv_cnt = 1.0 / (self.select_counts[others] + 1.0)
            p_exp = inv_cnt / np.sum(inv_cnt)
            explore_chosen.extend(self.rng.choice(others, size=need, replace=False, p=p_exp).tolist())

        return exploit_chosen + explore_chosen

    def on_round_end(self, *args, **kwargs):
        super().on_round_end(*args, **kwargs)
        succeeded = kwargs.get("succeeded", args[2] if len(args) > 2 else [])
        self.extra_comm_bytes_total += 8 * len(succeeded)  # loss + duration


class FairCSStrategy(BaseStrategy):
    """
    FairCS / FairFedCS (Shi et al., IEEE ICME 2023):
    Lyapunov optimization balancing participation virtual queue Z_i (fairness)
    with normalized client contribution/reputation utility.
    """

    name = "FairCS"

    def __init__(self, *args, lyapunov_V: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.V = lyapunov_V
        self.target_rate = self.K / self.num_clients
        self.virtual_queues = np.zeros(self.num_clients, dtype=np.float64)
        self.reputation = np.ones(self.num_clients, dtype=np.float64)

    def select_clients(self, round_idx: int) -> List[int]:
        if round_idx == 1:
            return self.rng.choice(self.num_clients, size=self.K, replace=False).tolist()

        # Normalized contribution utility (sample-weighted loss improvement / loss proxy + reputation)
        losses = self._imputed_losses(unseen_bonus=0.0)
        contrib = _minmax01(self.client_sizes * losses) * self.reputation
        # Drift-plus-penalty score: high virtual queue Z_i strictly boosts under-selected clients
        scores = self.virtual_queues + self.V * contrib
        scores = scores + self.rng.normal(0.0, 1e-6, size=self.num_clients)
        topk = np.argsort(scores)[-self.K :]
        return topk.tolist()

    def on_round_end(
        self,
        round_idx: int,
        selected: List[int],
        succeeded: List[int],
        failed: List[int],
        client_losses: Dict[int, float],
        client_durations: Dict[int, float],
        client_model_dists: Dict[int, float],
    ) -> None:
        super().on_round_end(
            round_idx, selected, succeeded, failed, client_losses, client_durations, client_model_dists
        )
        sel_set = set(selected)
        for i in range(self.num_clients):
            a_i = 1.0 if i in sel_set else 0.0
            self.virtual_queues[i] = max(self.virtual_queues[i] + self.target_rate - a_i, 0.0)
        # Soft reputation update (allows redemption as in Shi et al., 2023)
        for cid in succeeded:
            self.reputation[cid] = min(1.0, 0.9 * self.reputation[cid] + 0.1 * 1.0)
        for cid in failed:
            self.reputation[cid] = max(0.1, 0.7 * self.reputation[cid])
        self.extra_comm_bytes_total += 4 * len(succeeded)


class FedCWStrategy(BaseStrategy):
    """
    FedCW (Wu et al., CMC 2026 [Ref. 28]):
    Adaptive client selection based on Euclidean distance to global model combined with
    adaptive server-side aggregation weight allocation to mitigate non-IID drift.
    """

    name = "FedCW"

    def __init__(self, *args, dist_beta: float = 0.5, explore_prob: float = 0.2, **kwargs):
        super().__init__(*args, **kwargs)
        self.dist_beta = dist_beta
        self.explore_prob = explore_prob

    def select_clients(self, round_idx: int) -> List[int]:
        if round_idx == 1 or not np.any(self.observed_dist):
            return self.rng.choice(self.num_clients, size=self.K, replace=False).tolist()

        mean_d = float(np.mean(self.last_model_dists[self.observed_dist]))
        dists = np.where(self.observed_dist, self.last_model_dists, mean_d)
        # Clients closer to global model (smaller drift) with sufficient data receive higher selection score
        inv_drift = 1.0 / (dists + 1e-4)
        score = self.dist_beta * _minmax01(inv_drift) + (1.0 - self.dist_beta) * _minmax01(self.client_sizes)
        # Probabilistic selection with mild exploration floor
        logits = (score - np.max(score)) / 0.3
        probs = np.exp(logits)
        probs = probs / np.sum(probs)
        probs = (1.0 - self.explore_prob) * probs + self.explore_prob / self.num_clients
        probs = probs / np.sum(probs)
        return self.rng.choice(self.num_clients, size=self.K, replace=False, p=probs).tolist()

    def aggregation_weights(
        self,
        succeeded: List[int],
        client_model_dists: Dict[int, float],
    ) -> np.ndarray:
        """Adaptive aggregation weights combining data size and inverse Euclidean model distance."""
        sizes = np.array([self.client_sizes[cid] for cid in succeeded], dtype=np.float64)
        dists = np.array([client_model_dists.get(cid, 1.0) for cid in succeeded], dtype=np.float64)
        size_w = sizes / max(float(np.sum(sizes)), 1e-12)
        inv_d = 1.0 / (dists + float(np.mean(dists)) + 1e-6)
        dist_w = inv_d / max(float(np.sum(inv_d)), 1e-12)
        w = 0.5 * size_w + 0.5 * dist_w
        return w / np.sum(w)


class FedSAPSStrategy(BaseStrategy):
    """
    Proposed FedSAPS: Stage-Aware Probabilistic Client Selection.

    Fixes & formalizations for revision:
      - Data quality Q_i computed locally once at registration (1 scalar float, zero label-vector sharing).
      - Local loss L_i piggybacked only from selected clients (zero polling of unselected clients).
      - Bounded asymmetric reliability R_i in [0, 1], initialized at R_i^0 = 1.0:
          success -> min(1, R_i + delta_pos), fail -> max(0, R_i - delta_neg), unselected -> unchanged.
        Prevents selection-count bias under zero dropout while rapidly penalizing unreliable clients.
      - Cosine dynamic weighting + Z-score normalization + entropy-regularized Softmax sampling (tau).
    """

    name = "FedSAPS"

    def __init__(
        self,
        *args,
        tau: float = 0.8,
        alpha_min: float = 0.10,
        alpha_max: float = 0.40,
        gamma_min: float = 0.35,
        gamma_max: float = 0.75,
        delta_pos: float = 0.05,
        delta_neg: float = 0.35,
        stale_relax: float = 0.15,
        ablation_mode: str = "full",  # full | fixed_weight | wo_reliability | wo_fairness | wo_quality
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.tau = float(tau)
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.delta_pos = delta_pos
        self.delta_neg = delta_neg
        self.stale_relax = stale_relax
        self.ablation_mode = ablation_mode

        # Bounded reputation initialized neutrally at upper bound 1.0
        self.reputation = np.ones(self.num_clients, dtype=np.float64)
        self.est_losses = np.zeros(self.num_clients, dtype=np.float64)
        # One-time registration scalar Q_i (4 bytes per client)
        self.extra_comm_bytes_total = 4 * self.num_clients

        if ablation_mode != "full":
            self.name = f"FedSAPS_{ablation_mode}"

    def _dynamic_weights(self, round_idx: int) -> Tuple[float, float, float]:
        if self.ablation_mode == "fixed_weight":
            return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
        # round_idx in [1, total_rounds]
        progress = min(max((round_idx - 1) / max(self.total_rounds - 1, 1), 0.0), 1.0)
        rho_t = 0.5 * (1.0 - np.cos(np.pi * progress))
        alpha_t = self.alpha_min + (self.alpha_max - self.alpha_min) * rho_t
        gamma_t = self.gamma_max - (self.gamma_max - self.gamma_min) * rho_t
        beta_t = 1.0 - alpha_t - gamma_t
        return float(alpha_t), float(beta_t), float(gamma_t)

    def _imputed_est_losses(self) -> np.ndarray:
        if not np.any(self.observed_loss):
            return np.ones(self.num_clients, dtype=np.float64)
        mean_val = float(np.mean(self.est_losses[self.observed_loss]))
        out = self.est_losses.copy()
        out[~self.observed_loss] = mean_val
        return out

    def select_clients(self, round_idx: int) -> List[int]:
        alpha_t, beta_t, gamma_t = self._dynamic_weights(round_idx)

        raw_L = self._imputed_est_losses()
        raw_R = self.reputation.copy()
        raw_Q = self.client_qualities.copy()

        nL = _zscore(raw_L)
        nR = _zscore(raw_R)
        nQ = _zscore(raw_Q)

        if self.ablation_mode == "wo_reliability":
            s = alpha_t + gamma_t
            scores = (alpha_t / s) * nL + (gamma_t / s) * nQ
        elif self.ablation_mode == "wo_fairness":
            s = beta_t + gamma_t
            scores = (beta_t / s) * nR + (gamma_t / s) * nQ
        elif self.ablation_mode == "wo_quality":
            s = alpha_t + beta_t
            scores = (alpha_t / s) * nL + (beta_t / s) * nR
        else:
            scores = alpha_t * nL + beta_t * nR + gamma_t * nQ

        # Entropy-regularized Softmax distribution (Eq. 21)
        scaled = scores / max(self.tau, 1e-4)
        scaled = scaled - float(np.max(scaled))
        exp_s = np.exp(scaled)
        probs = exp_s / float(np.sum(exp_s))

        # Guard against numerical underflow when sampling without replacement
        probs = np.maximum(probs, 1e-12)
        probs = probs / float(np.sum(probs))

        return self.rng.choice(self.num_clients, size=self.K, replace=False, p=probs).tolist()

    def on_round_end(
        self,
        round_idx: int,
        selected: List[int],
        succeeded: List[int],
        failed: List[int],
        client_losses: Dict[int, float],
        client_durations: Dict[int, float],
        client_model_dists: Dict[int, float],
    ) -> None:
        super().on_round_end(
            round_idx, selected, succeeded, failed, client_losses, client_durations, client_model_dists
        )
        # Fresh loss update for participating clients + staleness relaxation for unselected clients
        if client_losses:
            round_mean_loss = float(np.mean(list(client_losses.values())))
            succ_set = set(client_losses.keys())
            for cid in range(self.num_clients):
                if cid in succ_set:
                    self.est_losses[cid] = client_losses[cid]
                elif self.observed_loss[cid]:
                    self.est_losses[cid] = (
                        (1.0 - self.stale_relax) * self.est_losses[cid]
                        + self.stale_relax * round_mean_loss
                    )
        for cid in succeeded:
            self.reputation[cid] = min(1.0, self.reputation[cid] + self.delta_pos)
        for cid in failed:
            self.reputation[cid] = max(0.0, self.reputation[cid] - self.delta_neg)
        # 1 scalar loss (4 bytes) piggybacked per succeeded client
        self.extra_comm_bytes_total += 4 * len(succeeded)


def build_strategy(
    method: str,
    num_clients: int,
    clients_per_round: int,
    total_rounds: int,
    client_sizes: np.ndarray,
    client_qualities: np.ndarray,
    seed: int,
    tau: float = 0.8,
    deadline: Optional[float] = None,
) -> BaseStrategy:
    common = dict(
        num_clients=num_clients,
        clients_per_round=clients_per_round,
        total_rounds=total_rounds,
        client_sizes=client_sizes,
        client_qualities=client_qualities,
        seed=seed,
    )
    if method == "FedAvg":
        return FedAvgStrategy(**common)
    if method == "PoC":
        return PoCStrategy(**common, candidate_factor=3)
    if method == "Oort":
        return OortStrategy(**common, explore_eps=0.2, system_alpha=2.0, deadline=deadline)
    if method == "FairCS":
        return FairCSStrategy(**common, lyapunov_V=0.5)
    if method == "FedCW":
        return FedCWStrategy(**common, dist_beta=0.5, explore_prob=0.2)
    if method == "FedSAPS":
        return FedSAPSStrategy(**common, tau=tau, ablation_mode="full")
    if method.startswith("FedSAPS_"):
        mode = method.replace("FedSAPS_", "")
        return FedSAPSStrategy(**common, tau=tau, ablation_mode=mode)
    raise ValueError(f"Unknown method: {method}")
