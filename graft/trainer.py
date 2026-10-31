# -*- coding: utf-8 -*-
"""Training loop for GRAFT: RecBole's Trainer with a warm-up + cosine schedule and bf16 autocast.

``GraftTrainer._train_epoch`` is adapted from ``recbole.trainer.Trainer._train_epoch`` (RecBole
1.2.0, MIT License). Differences: the autocast dtype is bf16 (fp16 with a GradScaler only on GPUs
without bf16), and the learning rate follows a per-step schedule: linear warm-up over
``warmup_steps`` steps, then cosine decay to zero over ``epochs * steps_per_epoch`` steps. The
schedule length is the full epoch budget and does not depend on early stopping.

The optimizer (``learner: adamw``), weight decay, and gradient clipping (``clip_grad_norm``) are
RecBole's own; ``enable_amp: true`` and ``enable_scaler: false`` select bf16 autocast.
"""

import math

import torch
from torch.cuda import amp
from torch.nn.utils.clip_grad import clip_grad_norm_

from graft.compat import apply_recbole_compat

apply_recbole_compat()

from recbole.trainer import Trainer  # noqa: E402

__all__ = ["GraftTrainer", "cosine_with_warmup", "register_graft_trainer"]


def cosine_with_warmup(warmup, total_steps):
    """LR multiplier: (step + 1) / warmup during warm-up, then 0.5 (1 + cos(pi * progress))."""

    def _lr_lambda(step):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    return _lr_lambda


class GraftTrainer(Trainer):
    def __init__(self, config, model):
        super().__init__(config, model)
        self._warmup = int(config["warmup_steps"] or 0)
        dev_type = getattr(self.device, "type", "cpu")
        if dev_type == "cuda" and not torch.cuda.is_bf16_supported():
            self._amp_dtype = torch.float16          # fp16 needs loss scaling
            self.enable_scaler = torch.cuda.is_available()
        else:
            self._amp_dtype = torch.bfloat16         # CPU or bf16-capable GPU
        self._sched = None
        self._total_steps = None

    def _ensure_sched(self, train_data):
        if self._sched is not None:
            return
        steps_per_epoch = max(1, len(train_data))
        self._total_steps = max(1, self.epochs * steps_per_epoch)
        self._sched = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, cosine_with_warmup(self._warmup, self._total_steps)
        )
        self.logger.info(
            f"[GraftTrainer] LR schedule: linear warm-up {self._warmup} -> cosine over "
            f"{self._total_steps} steps ({self.epochs} ep x {steps_per_epoch} it); "
            f"amp={self.enable_amp} dtype={self._amp_dtype} clip={self.clip_grad_norm} "
            f"learner={self.learner}"
        )

    def _train_epoch(self, train_data, epoch_idx, loss_func=None, show_progress=False):
        self._ensure_sched(train_data)
        self.model.train()
        loss_func = loss_func or self.model.calculate_loss
        total_loss = None
        scaler = amp.GradScaler(enabled=self.enable_scaler)
        for _batch_idx, interaction in enumerate(train_data):
            interaction = interaction.to(self.device)
            self.optimizer.zero_grad()
            with torch.autocast(device_type=self.device.type, enabled=self.enable_amp, dtype=self._amp_dtype):
                losses = loss_func(interaction)
            if isinstance(losses, tuple):
                loss = sum(losses)
                loss_tuple = tuple(per.item() for per in losses)
                total_loss = (
                    loss_tuple if total_loss is None
                    else tuple(map(sum, zip(total_loss, loss_tuple)))
                )
            else:
                loss = losses
                total_loss = losses.item() if total_loss is None else total_loss + losses.item()
            self._check_nan(loss)
            scaler.scale(loss).backward()
            if self.clip_grad_norm:
                clip_grad_norm_(self.model.parameters(), **self.clip_grad_norm)
            scaler.step(self.optimizer)
            scaler.update()
            self._sched.step()
        return total_loss


def register_graft_trainer():
    """Make RecBole's ``get_trainer`` return :class:`GraftTrainer` for the GRAFT model."""
    import recbole.quick_start.quick_start as qs
    import recbole.utils as rutils

    orig = qs.get_trainer

    def _patched(model_type, model_name):
        if str(model_name).upper() == "GRAFT":
            return GraftTrainer
        return orig(model_type, model_name)

    qs.get_trainer = _patched
    rutils.get_trainer = _patched
    return GraftTrainer
