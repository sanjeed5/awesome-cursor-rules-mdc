---
name: pytorch
description: Write correct PyTorch training and inference code. Use when writing or reviewing a training loop, Dataset or DataLoader, mixed precision, torch.compile, checkpoints or model export, or when a model trains slowly, runs out of memory, or gives NaN or unrepeatable results.
license: MIT
metadata:
  targets: "PyTorch 2.16"
  reviewed: "2026-12-23"
---

# PyTorch

## Training loop

These are the steps that are easy to get wrong:

1. Call `model.train()` before training and `model.eval()` before evaluation. This changes dropout and batch norm. It doesn't turn off gradients.
2. Wrap evaluation in `torch.inference_mode()`. This turns off gradients. It doesn't change dropout.
3. Run only the forward pass and loss inside `autocast`. Keep `backward()` outside.
4. With `float16`, use a `GradScaler`, and call `scaler.unscale_(optimizer)` before clipping gradients. `bfloat16` doesn't need a scaler.
5. When accumulating gradients, divide the loss by the number of steps, and don't drop the last partial group.
6. Call `scheduler.step()` after `optimizer.step()`.
7. Save the total loss with `loss.detach()`. Adding up `loss` itself keeps every graph in memory. Calling `loss.item()` on every step makes the GPU wait.

```python
# train.py
from collections.abc import Iterable
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

Batch = tuple[Tensor, Tensor]


def pick_device() -> torch.device:
    device = torch.accelerator.current_accelerator(check_available=True)
    return device or torch.device("cpu")


def train_epoch(
    model: nn.Module,
    loader: DataLoader[Batch],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    accumulate: int = 1,
    max_norm: float = 1.0,
) -> float:
    model.train()
    total = torch.zeros((), device=device)
    seen = 0
    batches = len(loader)
    optimizer.zero_grad(set_to_none=True)

    for step, (inputs, targets) in enumerate(loader, start=1):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            loss = F.cross_entropy(model(inputs), targets)

        # The last group can be smaller than `accumulate`.
        group_start = (step - 1) // accumulate * accumulate
        group_size = min(accumulate, batches - group_start)
        (loss / group_size).backward()

        if step % accumulate == 0 or step == batches:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total += loss.detach() * len(targets)
        seen += len(targets)

    return (total / seen).item()


@torch.inference_mode()
def accuracy(model: nn.Module, loader: Iterable[Batch], device: torch.device) -> float:
    model.eval()
    correct = torch.zeros((), device=device)
    seen = 0
    for inputs, targets in loader:
        predictions = model(inputs.to(device)).argmax(dim=-1)
        correct += (predictions == targets.to(device)).sum()
        seen += len(targets)
    return (correct / seen).item()


def save_checkpoint(
    path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int
) -> None:
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path, model: nn.Module, optimizer: torch.optim.Optimizer
) -> int:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    epoch: int = state["epoch"]
    return epoch
```

## Models

- Return raw logits. `cross_entropy` and `binary_cross_entropy_with_logits` apply softmax or sigmoid themselves, so adding your own trains the wrong thing without an error.
- Keep layers in `nn.ModuleList` or `nn.ModuleDict`. The optimizer never sees layers in a plain list or dict.
- Use `register_buffer()` for tensors that aren't trained, so they move with `.to(device)`.
- Call `model(x)`, not `model.forward(x)`, which skips hooks.
- Use `F.scaled_dot_product_attention` instead of writing attention by hand.

## Speed

- Fix the input pipeline first. If the GPU is idle between steps, raise `num_workers` and set `pin_memory=True` and `persistent_workers=True`.
- Then try `torch.compile(model)`. The first steps are slow while it compiles, so don't time those. If input shapes change a lot, pad to a few fixed sizes.
- Save the original model's `state_dict()`. A compiled model's keys start with `_orig_mod.`.
- GPU work runs asynchronously. Call `torch.accelerator.synchronize()` before reading a timer.
- For several GPUs, use `DistributedDataParallel` or FSDP, not `nn.DataParallel`. Call `sampler.set_epoch(epoch)` every epoch, or the shuffle order repeats.

## Old APIs

| Old | Current |
|---|---|
| `torch.cuda.amp.autocast()` | `torch.autocast(device_type="cuda")` |
| `torch.cuda.amp.GradScaler()` | `torch.amp.GradScaler("cuda")` |
| `torch.jit.script`, `trace`, `load`, `save` | Removed in 2.16. Use `torch.compile` to run faster and `torch.export` to export |
| `torch.load(path, weights_only=False)` | `torch.load(path, weights_only=True)` |

`weights_only=False` can run code hidden in the file. Never use it on a file you didn't create. `weights_only=True` has been the default since 2.6. Since 2.16, it rejects checkpoints in the format used before PyTorch 1.6. For sharing weights, prefer `safetensors`.

## When something goes wrong

- **Loss doesn't fall:** try to overfit one small batch. If that fails, the bug is in the model, loss or labels, not the settings.
- **NaN:** find the first bad operation with `torch.autograd.set_detect_anomaly(True)`, then turn it off because it's slow.
- **Out of memory:** check for stored losses or outputs that still have a graph, then reduce the batch size and accumulate gradients.
- **Loss looks right but learning is wrong:** compare shapes. `(N,)` against `(N, 1)` broadcasts to `(N, N)` with only a warning.
- **Unrepeatable results:** set `torch.manual_seed()`, pass a seeded `generator` to `DataLoader`, and seed other libraries in `worker_init_fn`.
