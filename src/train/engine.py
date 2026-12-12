"""Training of one fold: optimiser, schedule, AMP, train/validation loops, early stopping."""

import math

import numpy as np
import pandas as pd
import torch

from src.data.dataset import make_loaders
from src.data.transforms import CutMix
from src.eval.metrics import compute_metrics, softmax_np
from src.eval.plot import plot_history
from src.inference.predict import predict_logits_tta
from src.models.ema import ModelEma
from src.models.factory import build_model, param_groups
from src.train.losses import SoftTargetLoss, smooth_one_hot
from utils.device import (
    autocast_context, get_device, make_grad_scaler, peak_memory_gb, reset_peak_memory,
    to_device, use_amp,
)
from utils.helpers import AverageMeter, Timer
from utils.logger import get_logger
from utils.seed import seed_everything

logger = get_logger(__name__)


def lr_at_step(step, base_lr, total_steps, warmup_steps, start_factor, min_lr):
    """Learning rate at an optimiser step: linear warm-up, then cosine to ``min_lr``."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (start_factor + (1.0 - start_factor) * step / warmup_steps)
    floor = min(min_lr, base_lr)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return floor + 0.5 * (base_lr - floor) * (1.0 + math.cos(math.pi * progress))


def set_learning_rates(optimizer, base_lrs, step, total_steps, warmup_steps, cfg):
    """Write the scheduled learning rate into every parameter group."""
    for group, base in zip(optimizer.param_groups, base_lrs):
        group["lr"] = lr_at_step(
            step, base, total_steps, warmup_steps, cfg.sched.warmup_start_factor, cfg.sched.min_lr,
        )


def build_optimizer(model, cfg):
    """Return (AdamW over ``param_groups``, peak learning rate of each group)."""
    groups = param_groups(model, cfg.optim.lr_backbone, cfg.optim.lr_head, cfg.optim.weight_decay)
    optimizer = torch.optim.AdamW(groups, betas=tuple(cfg.optim.betas))
    return optimizer, [group["lr"] for group in optimizer.param_groups]


def train_step(model, ema, optimizer, scaler, loss_fn, images, targets, cfg, device, amp):
    """One optimisation step (forward, backward, clip, update, EMA); returns (loss, detached logits)."""
    with autocast_context(device, amp):
        logits = model(images)
    loss = loss_fn(logits, targets)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    if cfg.optim.clip_norm:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.clip_norm)
    scaler.step(optimizer)
    scaler.update()
    if ema is not None:
        ema.update(model)
    return loss.item(), logits.detach()


def train_one_epoch(model, ema, loader, optimizer, base_lrs, scaler, loss_fn, mixer, schedule,
                    cfg, device, amp, use_cutmix):
    """Run one training epoch and return a dict of loss, acc, seconds and images.

    ``schedule`` holds step, total and warmup; ``step`` is advanced in place.
    """
    model.train()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    n_classes = len(cfg.classes)
    n_images = 0
    with Timer() as timer:
        for images, labels in loader:
            images = to_device(images, device, cfg.train.channels_last)
            labels = labels.to(device)
            targets = smooth_one_hot(labels, n_classes, cfg.loss.label_smoothing)
            if use_cutmix:
                images, targets = mixer(images, targets)
            set_learning_rates(optimizer, base_lrs, schedule["step"], schedule["total"],
                               schedule["warmup"], cfg)
            loss, logits = train_step(model, ema, optimizer, scaler, loss_fn, images, targets,
                                      cfg, device, amp)
            batch = labels.size(0)
            loss_meter.update(loss, batch)
            acc_meter.update((logits.argmax(1) == labels).float().mean().item(), batch)
            schedule["step"] += 1
            n_images += batch
    return {"loss": loss_meter.mean, "acc": acc_meter.mean,
            "seconds": timer.elapsed, "images": n_images}


def save_checkpoint(model, cfg, path, extra=None):
    """Save weights together with the configuration that produced them."""
    payload = {"state_dict": model.state_dict(), "config": cfg.to_dict()}
    payload.update(extra or {})
    torch.save(payload, path)
    return path


def fit(cfg, train_df, valid_df, fold, run_dirs, epoch_callback=None):
    """Train one fold, keep the best EMA checkpoint and return history, best metrics and logits.

    Args:
        epoch_callback: optional ``f(epoch, balanced_accuracy)``; may raise to stop the run.
    """
    seed = cfg.seed + fold
    seed_everything(seed)
    device = get_device()
    amp = use_amp(cfg.train.amp, device)
    tag = f"f{fold}_s{cfg.seed}"

    train_loader, valid_loader = make_loaders(train_df, valid_df, cfg)
    model = build_model(cfg).to(device)
    ema = ModelEma(model, cfg.train.ema_decay)
    optimizer, base_lrs = build_optimizer(model, cfg)
    scaler = make_grad_scaler(device, amp)
    loss_fn = SoftTargetLoss()
    mixer = CutMix(cfg.aug.cutmix.alpha, cfg.aug.cutmix.p, rng=np.random.RandomState(seed))

    epochs = cfg.train.epochs
    steps_per_epoch = len(train_loader)
    schedule = {"step": 0, "total": epochs * steps_per_epoch,
                "warmup": cfg.sched.warmup_epochs * steps_per_epoch}
    backbone_group = next(g for g in optimizer.param_groups if g["name"] == "backbone.decay")
    best = {"score": -np.inf, "epoch": -1, "metrics": None, "logits": None, "labels": None}
    bad_epochs, history = 0, []
    best_path = run_dirs["checkpoints"] / f"{tag}_best.pt"
    last_path = run_dirs["checkpoints"] / f"{tag}_last.pt"

    reset_peak_memory(device)
    train_seconds, train_images = 0.0, 0
    logger.info("fold %d: %d train / %d valid images, %d steps per epoch, device %s, amp %s",
                fold, len(train_df), len(valid_df), steps_per_epoch, device, amp)

    for epoch in range(epochs):
        use_cutmix = epoch < epochs - cfg.aug.cutmix.off_last_epochs
        stats = train_one_epoch(model, ema, train_loader, optimizer, base_lrs, scaler, loss_fn,
                                mixer, schedule, cfg, device, amp, use_cutmix)
        train_seconds += stats["seconds"]
        train_images += stats["images"]

        logits, labels = predict_logits_tta(ema.module, valid_loader, device, amp, tta=False,
                                            channels_last=cfg.train.channels_last)
        metrics = compute_metrics(labels, softmax_np(logits), cfg)
        score = metrics["bal_acc"] - cfg.early_stop.nll_weight * metrics["nll"]
        row = {"epoch": epoch, "train_loss": stats["loss"], "train_acc": stats["acc"],
               "lr": backbone_group["lr"], "score": score, **metrics}
        history.append(row)
        logger.info(
            "fold %d epoch %02d/%d | loss %.4f | val bal_acc %.4f acc %.4f auc %.4f mel_sens %.4f nll %.4f | lr %.2e",
            fold, epoch + 1, epochs, stats["loss"], metrics["bal_acc"], metrics["acc"],
            metrics["macro_auc"], metrics["mel_sens"], metrics["nll"], row["lr"],
        )

        if score > best["score"]:
            best.update(score=score, epoch=epoch, metrics=metrics, logits=logits, labels=labels)
            bad_epochs = 0
            save_checkpoint(ema.module, cfg, best_path, {"fold": fold, "epoch": epoch})
        elif epoch >= cfg.early_stop.start_epoch:
            bad_epochs += 1

        if epoch_callback is not None:
            epoch_callback(epoch, metrics["bal_acc"])
        if bad_epochs >= cfg.early_stop.patience:
            logger.info("fold %d: early stopping after epoch %d", fold, epoch + 1)
            break

    save_checkpoint(ema.module, cfg, last_path, {"fold": fold, "epoch": epoch})
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(run_dirs["logs"] / f"history_{tag}.csv", index=False)
    plot_history(history_frame, run_dirs["plots"] / f"curves_{tag}.png")

    return {
        "fold": fold, "seed": cfg.seed, "history": history_frame,
        "best_epoch": best["epoch"], "best_score": best["score"], "best_metrics": best["metrics"],
        "val_logits": best["logits"], "val_labels": best["labels"],
        "val_ids": valid_df["image_id"].tolist(),
        "best_ckpt": str(best_path), "last_ckpt": str(last_path),
        "train_seconds": train_seconds,
        "images_per_second": train_images / max(train_seconds, 1e-9),
        "peak_gb": peak_memory_gb(device), "epochs_run": len(history),
    }
