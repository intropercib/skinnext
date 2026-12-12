"""Pre-flight checks of the pipeline on a small balanced batch (experiment e0_smoke)."""

import math
import time

import numpy as np
import pandas as pd
import torch

from experiments.common import load_dev_test, prepare_data
from src.config import Config, get_run_dirs
from src.data.dataset import LesionDS, make_train_loader, read_image
from src.data.sampling import class_counts, class_sampling_probs
from src.data.transforms import build_eval_transform, build_train_transform, get_mean_std
from src.eval.plot import plot_image_grid, plot_lr_range
from src.models.factory import build_model
from src.train.engine import build_optimizer, train_step
from src.train.losses import SoftTargetLoss, smooth_one_hot
from utils.device import (
    get_device, make_grad_scaler, peak_memory_gb, reset_peak_memory, to_device, use_amp,
)
from utils.helpers import save_json
from utils.logger import get_logger
from utils.seed import seed_everything

logger = get_logger(__name__)


def balanced_subset(df, n_images, n_classes, seed=0):
    """Pick ``n_images`` rows that are as class balanced as possible (round robin over the classes)."""
    rng = np.random.RandomState(seed)
    per_class = [df[df["y"] == c].sample(frac=1.0, random_state=rng.randint(1 << 30)) for c in range(n_classes)]
    rows, position = [], 0
    while len(rows) < n_images and any(position < len(p) for p in per_class):
        for part in per_class:
            if position < len(part) and len(rows) < n_images:
                rows.append(part.iloc[position])
        position += 1
    return pd.DataFrame(rows).reset_index(drop=True)


def denormalize(tensor, cfg):
    """Convert a normalised CHW tensor back to an RGB uint8 image."""
    mean, std = get_mean_std(cfg)
    image = tensor.cpu().numpy().transpose(1, 2, 0) * np.array(std) + np.array(mean)
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def load_batch(subset, cfg):
    """Eval-transformed image tensor (N, 3, H, W) and label tensor of a table."""
    dataset = LesionDS(subset, build_eval_transform(cfg))
    images = torch.stack([dataset[i][0] for i in range(len(dataset))])
    return images, torch.tensor(dataset.labels)


def smoothing_floor(n_classes, smoothing):
    """Lowest reachable loss with label smoothing: the entropy of the smoothed target."""
    high = 1.0 - smoothing + smoothing / n_classes
    low = smoothing / n_classes
    return -(high * math.log(high) + (n_classes - 1) * low * math.log(low)) if smoothing > 0 else 0.0


def _result(passed, detail, advisory=False, **extra):
    """Uniform result record of one check."""
    return {"passed": passed, "advisory": advisory, "detail": detail, **extra}


def _fresh_training(cfg, device, amp, regularise=True):
    """New model, optimiser and scaler for one check (copy of cfg with regularisation off)."""
    local = Config(cfg.to_dict())
    if not regularise:
        local.model.drop_rate, local.model.drop_path, local.aug.cutmix.p = 0.0, 0.0, 0.0
    model = build_model(local).to(device)
    optimizer, base_lrs = build_optimizer(model, local)
    return local, model, optimizer, base_lrs, make_grad_scaler(device, amp)


def _set_group_lrs(optimizer, rates):
    """Write one learning rate per parameter group."""
    for group, rate in zip(optimizer.param_groups, rates):
        group["lr"] = rate


def check_augmentation(cfg, subset, run_dirs):
    """Write a train/eval grid and verify the eval pipeline is deterministic."""
    train_tf = build_train_transform(cfg, seed=cfg.seed)
    eval_tf = build_eval_transform(cfg)
    images, titles, deterministic = [], [], True
    for row in subset.head(cfg.smoke.grid_images).itertuples():
        raw = read_image(row.path)
        first, second = eval_tf(image=raw)["image"], eval_tf(image=raw)["image"]
        deterministic = deterministic and torch.equal(first, second)
        images += [denormalize(train_tf(image=raw)["image"], cfg), denormalize(first, cfg)]
        titles += [f"train: {cfg.classes[row.y]}", f"eval: {cfg.classes[row.y]}"]
    path = plot_image_grid(images, titles, run_dirs["plots"] / "smoke_augmentation_grid.png", columns=4)
    return _result(deterministic, f"eval pipeline deterministic={deterministic}, grid at {path}")


def check_sampler(cfg, dev):
    """Empirical class frequencies of the sampler against their theoretical values."""
    loader = make_train_loader(dev, cfg)
    y = dev["y"].to_numpy()
    needed = cfg.smoke.sampler_batches * cfg.train.batch_size
    draws = []
    while sum(len(d) for d in draws) < needed:
        draws.append(y[list(loader.sampler)])
    drawn = np.concatenate(draws)
    empirical = np.bincount(drawn, minlength=len(cfg.classes)) / len(drawn)
    q = cfg.loss.sampling_q if cfg.loss.sampler == "sqrt_frequency" else 1.0
    expected = class_sampling_probs(class_counts(y, len(cfg.classes)), q)
    worst = float(np.abs(empirical - expected).max())
    return _result(worst <= cfg.smoke.sampler_tol, f"max |empirical - expected| = {worst:.4f} over {len(drawn)} draws",
                   max_deviation=worst)


@torch.no_grad()
def check_initial_loss(cfg, images, labels, device):
    """Before any update the loss must be close to ln(K)."""
    model = build_model(cfg).to(device).eval()
    targets = smooth_one_hot(labels.to(device), len(cfg.classes), cfg.loss.label_smoothing)
    loss = SoftTargetLoss()(model(to_device(images, device, cfg.train.channels_last)), targets).item()
    expected = math.log(len(cfg.classes))
    return _result(abs(loss - expected) <= cfg.smoke.init_loss_tol,
                   f"initial loss {loss:.4f}, ln(K) = {expected:.4f}", loss=loss)


def check_overfit(cfg, images, labels, device, amp):
    """Overfit the batch without augmentation or dropout; accuracy must reach 100%."""
    local, model, optimizer, base_lrs, scaler = _fresh_training(cfg, device, amp, regularise=False)
    n_classes = len(local.classes)
    batch = to_device(images, device, local.train.channels_last)
    targets = smooth_one_hot(labels.to(device), n_classes, local.loss.label_smoothing)
    loss_fn = SoftTargetLoss()
    model.train()
    for step in range(cfg.smoke.overfit_steps):
        factor = min(1.0, (step + 1) / cfg.smoke.warmup_steps)
        _set_group_lrs(optimizer, [base * factor for base in base_lrs])
        loss, logits = train_step(model, None, optimizer, scaler, loss_fn, batch, targets, local, device, amp)
    accuracy = (logits.argmax(1).cpu() == labels).float().mean().item()
    floor = smoothing_floor(n_classes, local.loss.label_smoothing)
    passed = accuracy == 1.0 and loss <= floor + cfg.smoke.overfit_loss_margin
    return _result(passed, f"after {cfg.smoke.overfit_steps} steps: accuracy {accuracy:.3f}, loss {loss:.4f} "
                           f"(floor {floor:.4f})", accuracy=accuracy, loss=loss, floor=floor)


def check_lr_range(cfg, images, labels, device, amp, run_dirs):
    """Exponential LR sweep; suggests a band of 1/10 to 1/3 of the best learning rate (advisory)."""
    local, model, optimizer, _, scaler = _fresh_training(cfg, device, amp, regularise=True)
    steps = cfg.smoke.lr_range_steps
    lrs = np.geomspace(cfg.smoke.lr_range_min, cfg.smoke.lr_range_max, steps)
    ratio = local.optim.lr_head / local.optim.lr_backbone
    n_classes, batch_size = len(local.classes), local.train.batch_size
    rng = np.random.RandomState(cfg.seed)
    loss_fn = SoftTargetLoss()

    model.train()
    history, smooth, best = [], None, math.inf
    for lr in lrs:
        _set_group_lrs(optimizer, [lr * (ratio if g["name"].startswith("head") else 1.0)
                                   for g in optimizer.param_groups])
        picked = rng.choice(len(images), size=min(batch_size, len(images)), replace=False)
        batch = to_device(images[picked], device, local.train.channels_last)
        targets = smooth_one_hot(labels[picked].to(device), n_classes, local.loss.label_smoothing)
        loss, _ = train_step(model, None, optimizer, scaler, loss_fn, batch, targets, local, device, amp)
        smooth = loss if smooth is None else 0.9 * smooth + 0.1 * loss
        history.append(smooth)
        best = min(best, smooth)
        if not math.isfinite(loss) or smooth > 4 * best:
            break

    used = lrs[: len(history)]
    best_lr = float(used[int(np.argmin(history))])
    low, high = best_lr / 10, best_lr / 3
    plot_lr_range(used, history, run_dirs["plots"] / "smoke_lr_range.png")
    inside = low <= cfg.optim.lr_backbone <= high
    return _result(inside, f"lowest loss at lr {best_lr:.2e}; suggested backbone band {low:.2e} - {high:.2e}; "
                           f"configured {cfg.optim.lr_backbone:.2e}", advisory=True,
                   best_lr=best_lr, band=[low, high])


def check_throughput(cfg, images, labels, device, amp):
    """Images per second and peak memory (GPU only, advisory)."""
    if device.type != "cuda":
        return _result(None, "skipped: needs a GPU", advisory=True)
    local, model, optimizer, _, scaler = _fresh_training(cfg, device, amp)
    size = min(local.train.batch_size, len(images))
    batch = to_device(images[:size], device, local.train.channels_last)
    targets = smooth_one_hot(labels[:size].to(device), len(local.classes), local.loss.label_smoothing)
    model.train()
    train_step(model, None, optimizer, scaler, SoftTargetLoss(), batch, targets, local, device, amp)
    reset_peak_memory(device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(cfg.smoke.throughput_steps):
        train_step(model, None, optimizer, scaler, SoftTargetLoss(), batch, targets, local, device, amp)
    torch.cuda.synchronize()
    speed = cfg.smoke.throughput_steps * size / (time.perf_counter() - start)
    memory = peak_memory_gb(device)
    passed = speed >= cfg.smoke.min_images_per_second and memory <= cfg.smoke.max_peak_gb
    return _result(passed, f"{speed:.0f} images/s, peak memory {memory:.1f} GB", advisory=True,
                   images_per_second=speed, peak_gb=memory)


def check_amp(cfg, images, labels, device, amp):
    """A short run with the configured precision must stay finite."""
    local, model, optimizer, _, scaler = _fresh_training(cfg, device, amp)
    size = min(local.train.batch_size, len(images))
    n_classes = len(local.classes)
    loss_fn = SoftTargetLoss()
    rng = np.random.RandomState(cfg.seed)
    model.train()
    finite, scales = True, []
    for _ in range(cfg.smoke.amp_steps):
        picked = rng.choice(len(images), size=size, replace=False)
        batch = to_device(images[picked], device, local.train.channels_last)
        targets = smooth_one_hot(labels[picked].to(device), n_classes, local.loss.label_smoothing)
        loss, _ = train_step(model, None, optimizer, scaler, loss_fn, batch, targets, local, device, amp)
        finite = finite and math.isfinite(loss)
        if amp:
            scales.append(scaler.get_scale())
    stable = (not amp) or (min(scales) >= 1.0 and math.isfinite(max(scales)))
    detail = f"amp={amp}, all losses finite={finite}" + (f", loss scale {scales[0]:.0f} -> {scales[-1]:.0f}" if amp else "")
    return _result(finite and stable, detail)


def run_smoke(cfg):
    """Run every pre-flight check and write ``smoke_report.json``.

    Returns:
        dict with ``device``, ``checks`` (name -> result) and ``all_passed`` (non-advisory checks only).
    """
    run_dirs = get_run_dirs(cfg)
    prepare_data(cfg)
    dev, _ = load_dev_test(cfg)
    seed_everything(cfg.seed)
    device = get_device()
    amp = use_amp(cfg.train.amp, device)

    subset = balanced_subset(dev, cfg.smoke.n_images, len(cfg.classes))
    images, labels = load_batch(subset, cfg)
    logger.info("smoke test on %d images (%s), device %s", len(subset),
                np.bincount(labels.numpy(), minlength=len(cfg.classes)).tolist(), device)

    checks = {
        "augmentation": check_augmentation(cfg, subset, run_dirs),
        "sampler": check_sampler(cfg, dev),
        "initial_loss": check_initial_loss(cfg, images, labels, device),
        "overfit": check_overfit(cfg, images, labels, device, amp),
        "lr_range": check_lr_range(cfg, images, labels, device, amp, run_dirs),
        "throughput": check_throughput(cfg, images, labels, device, amp),
        "amp": check_amp(cfg, images, labels, device, amp),
    }
    for name, result in checks.items():
        status = "SKIP" if result["passed"] is None else ("PASS" if result["passed"] else "FAIL")
        logger.info("[%s] %s%s: %s", status, name, " (advisory)" if result["advisory"] else "", result["detail"])

    report = {
        "device": str(device), "checks": checks,
        "all_passed": all(r["passed"] for r in checks.values() if not r["advisory"]),
    }
    save_json(report, run_dirs["root"] / "smoke_report.json")
    return report
