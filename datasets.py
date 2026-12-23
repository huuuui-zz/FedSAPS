"""Datasets, reproducible Dirichlet non-IID partitioning, and local scalar PCDI computation."""
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as transforms


DEFAULT_DATA_ROOT = str(Path(__file__).resolve().parents[1] / "data")


def _dataset_to_tensors(dataset, mean, std) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert raw torchvision dataset to normalized float32 (X, y) tensors once in memory."""
    if hasattr(dataset, "data"):
        raw = dataset.data
        if isinstance(raw, np.ndarray):
            x = torch.from_numpy(raw)
        else:
            x = raw.clone()
        # Handle (N, H, W) grayscale vs (N, H, W, C) RGB vs (N, C, H, W) SVHN
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (N, 1, H, W)
        elif x.ndim == 4 and x.shape[-1] in (1, 3):
            x = x.permute(0, 3, 1, 2)  # (N, C, H, W)
        x = x.float().div_(255.0)
        mean_t = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)
        x = (x - mean_t) / std_t
        y = torch.from_numpy(get_targets_array(dataset)).long()
        return x, y
    # Fallback
    xs, ys = [], []
    for img, lbl in dataset:
        xs.append(img)
        ys.append(lbl)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def load_dataset_tensors(name: str, data_root: str = DEFAULT_DATA_ROOT):
    """Load dataset directly as normalized tensors (X_train, y_train, X_test, y_test, in_ch, n_cls)."""
    os.makedirs(data_root, exist_ok=True)
    key = name.lower().replace("-", "").replace("_", "")

    if key in ("fmnist", "fashionmnist"):
        trainset = torchvision.datasets.FashionMNIST(root=data_root, train=True, download=True)
        testset = torchvision.datasets.FashionMNIST(root=data_root, train=False, download=True)
        mean, std = (0.2860,), (0.3530,)
        x_tr, y_tr = _dataset_to_tensors(trainset, mean, std)
        x_te, y_te = _dataset_to_tensors(testset, mean, std)
        return x_tr, y_tr, x_te, y_te, 1, 10

    if key == "cifar10":
        trainset = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True)
        testset = torchvision.datasets.CIFAR10(root=data_root, train=False, download=True)
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        x_tr, y_tr = _dataset_to_tensors(trainset, mean, std)
        x_te, y_te = _dataset_to_tensors(testset, mean, std)
        return x_tr, y_tr, x_te, y_te, 3, 10

    if key == "svhn":
        trainset = torchvision.datasets.SVHN(root=data_root, split="train", download=True)
        testset = torchvision.datasets.SVHN(root=data_root, split="test", download=True)
        mean, std = (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)
        x_tr, y_tr = _dataset_to_tensors(trainset, mean, std)
        x_te, y_te = _dataset_to_tensors(testset, mean, std)
        return x_tr, y_tr, x_te, y_te, 3, 10

    if key == "mnist":
        trainset = torchvision.datasets.MNIST(root=data_root, train=True, download=True)
        testset = torchvision.datasets.MNIST(root=data_root, train=False, download=True)
        mean, std = (0.1307,), (0.3081,)
        x_tr, y_tr = _dataset_to_tensors(trainset, mean, std)
        x_te, y_te = _dataset_to_tensors(testset, mean, std)
        return x_tr, y_tr, x_te, y_te, 1, 10

    raise ValueError(f"Unsupported dataset: {name}")


def get_targets_array(dataset) -> np.ndarray:
    if hasattr(dataset, "targets"):
        t = dataset.targets
        return t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=np.int64)
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels, dtype=np.int64)
    return np.asarray([y for _, y in dataset], dtype=np.int64)


def partition_dirichlet(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    num_classes: int,
    seed: int,
    min_samples_per_client: int = 10,
) -> List[List[int]]:
    """
    Reproducible Dirichlet non-IID partitioning (Yurochkin et al., ICML 2019).
    Guarantees every client receives at least `min_samples_per_client` samples.
    """
    rng = np.random.default_rng(seed)

    for attempt in range(50):
        client_indices = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            cls_idx = np.where(labels == c)[0]
            rng.shuffle(cls_idx)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            split_points = (np.cumsum(proportions) * len(cls_idx)).astype(int)[:-1]
            for cid, part in enumerate(np.split(cls_idx, split_points)):
                client_indices[cid].extend(part.tolist())

        # Ensure minimum sample count by borrowing from largest client if needed
        sizes = [len(x) for x in client_indices]
        if min(sizes) >= min_samples_per_client:
            break
        if attempt >= 10:
            for cid in range(num_clients):
                while len(client_indices[cid]) < min_samples_per_client:
                    donor = int(np.argmax([len(x) for x in client_indices]))
                    client_indices[cid].append(client_indices[donor].pop())
            break

    for idxs in client_indices:
        rng.shuffle(idxs)
    return client_indices


def compute_local_pcdi_and_quality(
    labels_all: np.ndarray,
    client_indices: List[List[int]],
    num_classes: int,
    eps: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute client sample sizes, local PCDI, and scalar data quality Q_i = |D_i| / (PCDI_i + eps).
    In deployment, each client computes Q_i locally and reports only the single scalar Q_i.
    """
    n_clients = len(client_indices)
    sizes = np.zeros(n_clients, dtype=np.float64)
    pcdis = np.zeros(n_clients, dtype=np.float64)
    qualities = np.zeros(n_clients, dtype=np.float64)
    uniform = 1.0 / num_classes

    for cid, idxs in enumerate(client_indices):
        n_i = len(idxs)
        sizes[cid] = float(n_i)
        counts = np.bincount(labels_all[idxs], minlength=num_classes)
        probs = counts / max(counts.sum(), 1)
        pcdi = float(np.sum((probs - uniform) ** 2))
        pcdis[cid] = pcdi
        qualities[cid] = float(n_i) / (pcdi + eps)

    return sizes, pcdis, qualities


def build_federated_dataloaders(
    dataset_name: str,
    num_clients: int,
    alpha: float,
    batch_size: int,
    seed: int,
    data_root: str = DEFAULT_DATA_ROOT,
    device: torch.device = None,
) -> Dict:
    """Prepare pre-normalized tensors directly on target device (GPU) for fast batch slicing."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, y_tr, x_te, y_te, in_channels, num_classes = load_dataset_tensors(
        dataset_name, data_root
    )
    labels_all = y_tr.numpy()
    client_indices = partition_dirichlet(
        labels_all, num_clients=num_clients, alpha=alpha, num_classes=num_classes, seed=seed
    )
    sizes, pcdis, qualities = compute_local_pcdi_and_quality(
        labels_all, client_indices, num_classes=num_classes
    )

    x_tr_dev = x_tr.to(device, non_blocking=True)
    y_tr_dev = y_tr.to(device, non_blocking=True)
    x_te_dev = x_te.to(device, non_blocking=True)
    y_te_dev = y_te.to(device, non_blocking=True)

    client_idx_tensors = [
        torch.tensor(idxs, dtype=torch.long, device=device) for idxs in client_indices
    ]

    return {
        "x_train": x_tr_dev,
        "y_train": y_tr_dev,
        "x_test": x_te_dev,
        "y_test": y_te_dev,
        "client_idx_tensors": client_idx_tensors,
        "batch_size": batch_size,
        "in_channels": in_channels,
        "num_classes": num_classes,
        "client_sizes": sizes,
        "client_pcdis": pcdis,
        "client_qualities": qualities,
        "device": device,
    }
