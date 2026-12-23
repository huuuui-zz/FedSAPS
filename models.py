"""Lightweight MobileNetV2 model and standardized train/eval utilities for FedSAPS revision."""
import copy
import torch
import torch.nn as nn


class InvertedResidual(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int):
        super().__init__()
        hidden_dim = int(inp * expand_ratio)
        self.use_res_connect = (stride == 1 and inp == oup)

        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(inp, hidden_dim, 1, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))

        layers.append(
            nn.Conv2d(
                hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False
            )
        )
        layers.append(nn.BatchNorm2d(hidden_dim))
        layers.append(nn.ReLU6(inplace=True))

        layers.append(nn.Conv2d(hidden_dim, oup, 1, bias=False))
        layers.append(nn.BatchNorm2d(oup))

        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2Light(nn.Module):
    """Lightweight MobileNetV2 matching the manuscript architecture (Section 5.1)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10, width_mult: float = 1.0):
        super().__init__()
        input_channel = int(32 * width_mult)
        self.first = nn.Sequential(
            nn.Conv2d(
                in_channels, input_channel, kernel_size=3, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True),
        )

        inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 1],
            [6, 32, 3, 2],
            [6, 64, 4, 1],
            [6, 96, 3, 1],
        ]

        features = []
        ch = input_channel
        for t, c, n, s in inverted_residual_setting:
            out_ch = int(c * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(ch, out_ch, stride, t))
                ch = out_ch
        self.features = nn.Sequential(*features)

        last_channels = int(1280 * width_mult)
        self.conv_last = nn.Sequential(
            nn.Conv2d(ch, last_channels, 1, bias=False),
            nn.BatchNorm2d(last_channels),
            nn.ReLU6(inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(last_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.first(x)
        x = self.features(x)
        x = self.conv_last(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def count_model_bytes(model: nn.Module) -> int:
    """Return total float32 parameter payload size in bytes."""
    return sum(p.numel() * 4 for p in model.parameters())


def train_local(
    model: nn.Module,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    idx_tensor: torch.Tensor,
    batch_size: int = 32,
    lr: float = 0.01,
    momentum: float = 0.9,
    epochs: int = 1,
    generator: torch.Generator = None,
):
    """Perform local SGD training directly on GPU-resident tensors (single sync at end)."""
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    n = int(idx_tensor.numel())
    device = idx_tensor.device
    total_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    total_samples = 0

    for _ in range(epochs):
        perm = torch.randperm(n, device=device, generator=generator)
        shuffled = idx_tensor[perm]
        for start in range(0, n, batch_size):
            b_idx = shuffled[start : start + batch_size]
            bs = int(b_idx.numel())
            if bs < 2 and n >= 2:
                continue
            images = x_all[b_idx]
            labels = y_all[b_idx]
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss_sum = criterion(outputs, labels)
            (loss_sum / bs).backward()
            optimizer.step()
            total_loss_t += loss_sum.detach()
            total_samples += bs

    avg_loss = float(total_loss_t.item()) / max(total_samples, 1)
    return avg_loss


@torch.no_grad()
def evaluate_global(
    model: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int = 1024,
):
    """Evaluate global model directly on GPU-resident test tensors (single sync at end)."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    device = x_test.device
    total_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    correct_t = torch.zeros((), device=device, dtype=torch.long)
    total = int(y_test.numel())

    for start in range(0, total, batch_size):
        images = x_test[start : start + batch_size]
        labels = y_test[start : start + batch_size]
        outputs = model(images)
        total_loss_t += criterion(outputs, labels)
        correct_t += (outputs.argmax(dim=1) == labels).sum()

    mean_loss = float(total_loss_t.item()) / max(total, 1)
    acc_pct = 100.0 * float(correct_t.item()) / max(total, 1)
    return mean_loss, acc_pct


def clone_state_dict(model: nn.Module):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def state_dict_l2_distance(sd_a: dict, sd_b: dict) -> float:
    """Compute Euclidean distance between floating-point parameters (single GPU sync)."""
    sq_sum = None
    for k, va in sd_a.items():
        if va.is_floating_point():
            diff = va - sd_b[k]
            term = torch.sum(diff * diff)
            sq_sum = term if sq_sum is None else sq_sum + term
    return float(torch.sqrt(sq_sum).item()) if sq_sum is not None else 0.0
