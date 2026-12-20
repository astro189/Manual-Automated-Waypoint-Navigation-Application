"""Lightweight depthwise-separable PyTorch CNN for edge safety-zone classification & pruning."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, TensorDataset

SAFETY_CLASSES = ("free_corridor", "static_obstacle", "pedestrian_hazard", "stop_zone")


class DepthwiseSeparableBlock(nn.Module):
    """MobileNet-style depthwise separable convolution block for edge NPUs."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.depthwise(x)))
        x = self.act(self.bn2(self.pointwise(x)))
        return x


class SafetyZoneCNN(nn.Module):
    """Compact 4-class edge CNN (~35K params) operating on 64x64 BGR/RGB ROI patches."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
        )
        self.features = nn.Sequential(
            DepthwiseSeparableBlock(16, 32, stride=2),
            DepthwiseSeparableBlock(32, 64, stride=2),
            DepthwiseSeparableBlock(64, 96, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(96, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def generate_domain_patch_dataset(
    map_path: Path, samples_per_class: int = 120, patch_size: int = 64, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 64x64 visual patches seeded from MAWNA map + synthetic hazard/stop overlays."""
    rng = np.random.default_rng(seed)
    map_img = cv2.imread(str(map_path))
    if map_img is None:
        map_img = np.full((512, 512, 3), 245, dtype=np.uint8)

    images = []
    labels = []

    for cls_idx in range(4):
        for _ in range(samples_per_class):
            patch = np.zeros((patch_size, patch_size, 3), dtype=np.uint8)
            if cls_idx == 0:  # free_corridor: bright grid background with thin lines
                bg = int(rng.integers(225, 255))
                patch[:] = (bg, bg, bg)
                for g in range(int(rng.integers(12, 24)), patch_size, int(rng.integers(18, 28))):
                    cv2.line(patch, (g, 0), (g, patch_size), (40, 40, 40), 1)
                    cv2.line(patch, (0, g), (patch_size, g), (40, 40, 40), 1)
            elif cls_idx == 1:  # static_obstacle: dark solid block or textured wall
                dark = int(rng.integers(5, 45))
                patch[:] = (dark, dark, dark)
                if rng.random() > 0.4:
                    x0 = int(rng.integers(0, 20))
                    cv2.rectangle(patch, (x0, 0), (patch_size, patch_size), (dark + 15, dark + 15, dark + 15), -1)
            elif cls_idx == 2:  # pedestrian_hazard: yellow/orange/amber silhouette on corridor
                bg = int(rng.integers(200, 245))
                patch[:] = (bg, bg, bg)
                cx = int(rng.integers(20, 44))
                cy = int(rng.integers(22, 44))
                r = int(rng.integers(7, 13))
                color = (0, int(rng.integers(120, 210)), int(rng.integers(200, 255)))
                cv2.circle(patch, (cx, cy - 8), max(4, r // 2), color, -1)
                cv2.rectangle(patch, (cx - r // 2, cy - 3), (cx + r // 2, cy + r), color, -1)
            else:  # stop_zone: red octagonal/bar stop marker
                bg = int(rng.integers(190, 240))
                patch[:] = (bg, bg, bg)
                cx, cy = int(rng.integers(22, 42)), int(rng.integers(22, 42))
                r = int(rng.integers(11, 18))
                cv2.circle(patch, (cx, cy), r, (20, 20, int(rng.integers(190, 255))), -1)
                cv2.line(patch, (cx - r + 3, cy), (cx + r - 3, cy), (245, 245, 245), 3)

            noise = rng.normal(0, 6.0, patch.shape)
            noisy = np.clip(patch.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            rgb = cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
            images.append(rgb)
            labels.append(cls_idx)

    X = np.stack(images, axis=0)
    y = np.array(labels, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def train_safety_cnn(
    map_path: Path, epochs: int = 8, batch_size: int = 32, lr: float = 2e-3
) -> Tuple[SafetyZoneCNN, Dict[str, float]]:
    """Train SafetyZoneCNN on CPU in seconds and return model + validation accuracy."""
    torch.manual_seed(42)
    X, y = generate_domain_patch_dataset(map_path, samples_per_class=120)
    split = int(0.8 * len(X))
    train_ds = TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(y[:split]))
    val_x, val_y = torch.from_numpy(X[split:]), torch.from_numpy(y[split:])

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    model = SafetyZoneCNN(num_classes=len(SAFETY_CLASSES))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(val_x).argmax(dim=1)
        val_acc = float((preds == val_y).float().mean().item())
    return model, {"val_accuracy": val_acc, "num_params": float(sum(p.numel() for p in model.parameters()))}


def prune_safety_cnn(
    model: SafetyZoneCNN,
    amount: float = 0.35,
    map_path: Optional[Path] = None,
    finetune_epochs: int = 8,
) -> Tuple[SafetyZoneCNN, float]:
    """Apply L1 unstructured + structured pruning, fine-tune with masks, then bake sparsity."""
    import copy

    pruned = copy.deepcopy(model)
    pruned_layers = []
    for module in pruned.modules():
        if isinstance(module, nn.Conv2d):
            if module.groups == 1 and module.out_channels >= 32:
                prune.ln_structured(module, name="weight", amount=amount * 0.3, n=2, dim=0)
                prune.remove(module, "weight")
            prune.l1_unstructured(module, name="weight", amount=amount)
            pruned_layers.append(module)
        elif isinstance(module, nn.Linear):
            prune.l1_unstructured(module, name="weight", amount=amount)
            pruned_layers.append(module)

    if map_path is not None and finetune_epochs > 0:
        torch.manual_seed(42)
        X, y = generate_domain_patch_dataset(map_path, samples_per_class=120)
        split = int(0.8 * len(X))
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(y[:split])),
            batch_size=32,
            shuffle=True,
        )
        opt = torch.optim.Adam(pruned.parameters(), lr=2e-3)
        loss_fn = nn.CrossEntropyLoss()
        pruned.train()
        for _ in range(finetune_epochs):
            for bx, by in loader:
                opt.zero_grad()
                loss_fn(pruned(bx), by).backward()
                opt.step()

    for module in pruned_layers:
        prune.remove(module, "weight")
    pruned.eval()

    total_elems = 0
    zero_elems = 0
    for p in pruned.parameters():
        total_elems += p.numel()
        zero_elems += int((p == 0).sum().item())
    sparsity_pct = 100.0 * zero_elems / max(1, total_elems)
    return pruned, sparsity_pct
