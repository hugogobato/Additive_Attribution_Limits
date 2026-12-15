"""WP-5.2: Fast deterministic PyTorch ResNet-9 worker for CIFAR-10 end-to-end audit.

Designed to run sharded across Colab T4 GPUs (or any CUDA GPU) with strict per-run
seed isolation, logging correct-class margin, cross-entropy loss, and softmax
probability for ALL 10,000 CIFAR-10 test images per trained model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms

from src.multi_estimators import (
    sample_cube_masks,
    sample_quartet_masks,
    sample_saunshi_masks,
)
from src.spectral import select_optimal_scale


def conv_bn_act(c_in: int, c_out: int, pool: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.GELU(),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class ResNet9(nn.Module):
    """Standard fast CIFAR-10 ResNet-9 (DawnBench / MadryLab-style, ~2.4M params)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = conv_bn_act(3, 64)
        self.conv2 = conv_bn_act(64, 128, pool=True)
        self.res1 = nn.Sequential(conv_bn_act(128, 128), conv_bn_act(128, 128))
        self.conv3 = conv_bn_act(128, 256, pool=True)
        self.conv4 = conv_bn_act(256, 256, pool=True)
        self.res2 = nn.Sequential(conv_bn_act(256, 256), conv_bn_act(256, 256))
        self.head = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        return self.head(out)


def load_cifar10_tensors(data_dir: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load entire CIFAR-10 into normalized float16/float32 tensors on GPU for zero DataLoader overhead."""
    train_ds = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True)
    test_ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True)

    mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], dtype=torch.float32).view(1, 3, 1, 1)

    X_tr = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).float().div_(255.0)
    X_tr = (X_tr - mean) / std
    y_tr = torch.tensor(train_ds.targets, dtype=torch.long)

    X_te = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).float().div_(255.0)
    X_te = (X_te - mean) / std
    y_te = torch.tensor(test_ds.targets, dtype=torch.long)

    return X_tr.to(device), y_tr.to(device), X_te.to(device), y_te.to(device)


def random_crop_flip_batch(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Fast GPU vectorized random horizontal flip + random 4px reflect-pad crop."""
    B, C, H, W = x.shape
    # Horizontal flip with p=0.5
    flip = torch.rand((B,), generator=gen, device=x.device) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), torch.flip(x, dims=[3]), x)
    # Pad 4 pixels and random crop per image
    padded = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (B,), generator=gen, device=x.device)
    dx = torch.randint(0, 9, (B,), generator=gen, device=x.device)
    # Vectorized gather
    grid_y = dy[:, None, None] + torch.arange(H, device=x.device)[None, :, None]
    grid_x = dx[:, None, None] + torch.arange(W, device=x.device)[None, None, :]
    b_idx = torch.arange(B, device=x.device)[:, None, None]
    # Permute to (B, H, W, C) for advanced indexing, then back
    p_nhwc = padded.permute(0, 2, 3, 1)
    cropped = p_nhwc[b_idx, grid_y, grid_x]  # (B, H, W, C)
    return cropped.permute(0, 3, 1, 2).contiguous()


def train_one_resnet9(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    subset_idx: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 256,
    max_lr: float = 0.08,
    fixed_init_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Train one ResNet-9 on subset_idx and return (margins, ce_losses, probs, test_acc)."""
    init_seed = fixed_init_seed if fixed_init_seed is not None else seed
    torch.manual_seed(init_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(init_seed)
    model = ResNet9(num_classes=10).to(device)

    sub_t = torch.from_numpy(np.asarray(subset_idx, dtype=np.int64)).to(device)
    n_sub = len(sub_t)
    steps_per_epoch = (n_sub + batch_size - 1) // batch_size

    opt = torch.optim.SGD(model.parameters(), lr=max_lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lr, epochs=epochs, steps_per_epoch=steps_per_epoch, pct_start=0.25
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 7919)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_sub, generator=gen, device=device)
        for start in range(0, n_sub, batch_size):
            idx = sub_t[perm[start : start + batch_size]]
            xb = random_crop_flip_batch(X_tr[idx], gen)
            yb = y_tr[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(xb)
                loss = loss_fn(out, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

    model.eval()
    logits_list = []
    with torch.no_grad():
        for start in range(0, len(X_te), 1000):
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_list.append(model(X_te[start : start + 1000]).float().cpu())
    logits = torch.cat(logits_list, dim=0).numpy().astype(np.float64)
    y_np = y_te.cpu().numpy()

    acc = float((logits.argmax(axis=1) == y_np).mean())
    n = len(y_np)
    idx_ar = np.arange(n)
    correct = logits[idx_ar, y_np]
    masked = logits.copy()
    masked[idx_ar, y_np] = -np.inf
    margin = (correct - masked.max(axis=1)).astype(np.float32)
    shift = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(shift).sum(axis=1))
    log_p = shift[idx_ar, y_np] - lse
    ce_loss = (-log_p).astype(np.float32)
    prob = np.exp(log_p).astype(np.float32)
    return margin, ce_loss, prob, acc


def generate_design_manifest(experiment: str, master_seed: int = 20260419) -> tuple[np.ndarray, np.ndarray, dict]:
    """Deterministically generate all masks and seeds for a WP-5.2 ResNet-9 experiment.

    Returns (masks[M, V, k], seeds[M, V, R], meta).
    """
    d = 50000
    if experiment == "opt_p50_rand":
        k, M, R, fixed_init = 25000, 32, 4, None
        s = select_optimal_scale(d, k)[0]
        rng = np.random.default_rng(master_seed + 1001)
        masks = sample_quartet_masks(d, k, s, M, rng)
        seeds = rng.integers(1, 2**31 - 1, size=(M, 4, R), dtype=np.int64)
        meta = dict(experiment=experiment, method="OptContrast", d=d, k=k, s=int(s), M=M, V=4, R=R, fixed_init=fixed_init)
    elif experiment == "saunshi_p50_rand":
        k, M, R, rho, fixed_init = 25000, 42, 2, 0.25, None
        rng = np.random.default_rng(master_seed + 2002)
        masks, distances, weights = sample_saunshi_masks(d, k, M, rho, rng)
        seeds = rng.integers(1, 2**31 - 1, size=(M, 6, R), dtype=np.int64)
        meta = dict(
            experiment=experiment, method="SaunshiTuned", d=d, k=k, rho=rho,
            distances=[int(x) for x in distances], weights=[float(x) for x in weights],
            M=M, V=6, R=R, fixed_init=fixed_init,
        )
    elif experiment == "opt_p50_fixedinit":
        k, M, R, fixed_init = 25000, 16, 4, 20269999
        s = select_optimal_scale(d, k)[0]
        rng = np.random.default_rng(master_seed + 3003)
        masks = sample_quartet_masks(d, k, s, M, rng)
        seeds = rng.integers(1, 2**31 - 1, size=(M, 4, R), dtype=np.int64)
        meta = dict(experiment=experiment, method="OptContrast", d=d, k=k, s=int(s), M=M, V=4, R=R, fixed_init=fixed_init)
    elif experiment == "opt_p25_rand":
        k, M, R, fixed_init = 12500, 16, 4, None
        s = select_optimal_scale(d, k)[0]
        rng = np.random.default_rng(master_seed + 4004)
        masks = sample_quartet_masks(d, k, s, M, rng)
        seeds = rng.integers(1, 2**31 - 1, size=(M, 4, R), dtype=np.int64)
        meta = dict(experiment=experiment, method="OptContrast", d=d, k=k, s=int(s), M=M, V=4, R=R, fixed_init=fixed_init)
    elif experiment == "cube4_p50_rand":
        k, M, R, fixed_init = 25000, 8, 4, None
        rng = np.random.default_rng(master_seed + 5005)
        masks, sizes = sample_cube_masks(d, k, 4, M, rng)
        seeds = rng.integers(1, 2**31 - 1, size=(M, 16, R), dtype=np.int64)
        meta = dict(
            experiment=experiment, method="Cube4", d=d, k=k, q=4,
            sizes=[int(x) for x in sizes], M=M, V=16, R=R, fixed_init=fixed_init,
        )
    else:
        raise ValueError(f"Unknown experiment={experiment}")
    return masks, seeds, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--block-start", type=int, required=True)
    parser.add_argument("--block-end", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--data-dir", default="./cifar10_data")
    parser.add_argument("--out-file", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | exp={args.experiment} | blocks=[{args.block_start}, {args.block_end})", flush=True)
    X_tr, y_tr, X_te, y_te = load_cifar10_tensors(args.data_dir, device)
    masks, seeds, meta = generate_design_manifest(args.experiment)

    b0, b1 = args.block_start, min(args.block_end, meta["M"])
    n_b, V, R = b1 - b0, meta["V"], meta["R"]
    T = len(y_te)
    margins = np.empty((n_b, V, R, T), dtype=np.float32)
    ce_losses = np.empty((n_b, V, R, T), dtype=np.float32)
    probs = np.empty((n_b, V, R, T), dtype=np.float32)
    accs = np.empty((n_b, V, R), dtype=np.float32)

    t_start = time.time()
    done = 0
    total = n_b * V * R
    for bi, m in enumerate(range(b0, b1)):
        for v in range(V):
            for r in range(R):
                t0 = time.time()
                mg, ce, pr, acc = train_one_resnet9(
                    X_tr, y_tr, X_te, y_te,
                    masks[m, v], int(seeds[m, v, r]), device,
                    epochs=args.epochs, fixed_init_seed=meta["fixed_init"],
                )
                margins[bi, v, r] = mg
                ce_losses[bi, v, r] = ce
                probs[bi, v, r] = pr
                accs[bi, v, r] = acc
                done += 1
                if done % 8 == 0 or done == total:
                    elapsed = time.time() - t_start
                    eta = elapsed / done * (total - done)
                    print(
                        f"  [{done}/{total}] block={m} v={v} r={r} acc={acc:.4f} "
                        f"last={time.time()-t0:.1f}s elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                        flush=True,
                    )

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        margins=margins,
        ce_losses=ce_losses,
        probs=probs,
        accs=accs,
        block_start=b0,
        block_end=b1,
        meta_json=json.dumps(meta),
    )
    print(f"Saved {out_path} | mean_acc={accs.mean():.4f} | total_time={(time.time()-t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
