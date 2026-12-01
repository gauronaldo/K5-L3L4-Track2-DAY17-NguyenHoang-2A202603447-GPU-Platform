"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)

Change log (one tag per change, see submission/s1/OPTIMISE.md):
    workers4     NUM_WORKERS 0 -> 4                       (slower on Windows; reverted)
    gpu_preproc  loaders yield raw uint8 32x32 tensors; resize 32->64 + normalize on the GPU
    nosync       keep per-step losses on the GPU, copy them once per epoch (no .item() per step)
    batch        train batch 16 -> 64, inference batch 16 -> 256 (fewer, larger kernel launches)
    amp          fp16 autocast + GradScaler for training, fp16 weights for inference, channels_last
    b128         train batch 64 -> 128 (amortise AMP/GradScaler launch overhead over more images)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 128
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    """Raw uint8 images (N, 3, 32, 32), loaded once. No per-image PIL work on the CPU."""

    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()   # NHWC -> NCHW uint8
        self.y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class TensorBatches:
    """Slices whole batches out of the preloaded tensors (no per-item collate)."""

    def __init__(self, ds: ParcelImages, batch_size: int, shuffle: bool):
        self.dataset, self.batch_size, self.shuffle = ds, batch_size, shuffle

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        idx = torch.randperm(n) if self.shuffle else None
        for i in range(0, n, self.batch_size):
            if idx is None:
                yield self.dataset.x[i:i + self.batch_size], self.dataset.y[i:i + self.batch_size]
            else:
                j = idx[i:i + self.batch_size]
                yield self.dataset.x[j], self.dataset.y[j]


_NORM: dict = {}


def gpu_preprocess(x: torch.Tensor) -> torch.Tensor:
    """uint8 (N,3,32,32) on device -> normalized float (N,3,64,64), same maths as the PIL path."""
    key = x.device
    if key not in _NORM:
        _NORM[key] = (torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1),
                      torch.tensor(STD, device=x.device).view(1, 3, 1, 1))
    mean, std = _NORM[key]
    x = F.interpolate(x.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    x = x.round_().clamp_(0, 255).div_(255.0)          # PIL stores the resized image as uint8
    return (x - mean) / std


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return TensorBatches(ParcelImages("train"), BATCH_SIZE, shuffle=True)


def infer_loader():
    return TensorBatches(ParcelImages("test"), INFER_BATCH, shuffle=False)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    use_amp = device.type == "cuda"
    model.to(memory_format=torch.channels_last)          # NHWC: what fp16 tensor-core convs want
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    losses = []                       # stays on the GPU: no host sync inside the loop
    for step, (x, y) in enumerate(loader):
        x = gpu_preprocess(x.to(device, non_blocking=True)).contiguous(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())
    out = torch.stack(losses).float().cpu().tolist()   # one sync per epoch instead of per step
    for step in range(0, len(out), 100):
        print(f"  step {step:4d}  loss {np.mean(out[max(0, step - 99):step + 1]):.3f}")
    return out


def prepare_for_inference(model, device):
    model = model.to(device).eval().to(memory_format=torch.channels_last)
    return model.half() if device.type == "cuda" else model


@torch.no_grad()
def infer_step(model, x):
    dtype = next(model.parameters()).dtype
    return model(gpu_preprocess(x).to(dtype).contiguous(memory_format=torch.channels_last))
