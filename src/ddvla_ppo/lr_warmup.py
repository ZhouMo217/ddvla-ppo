"""Constant LR with a linear warm-up that does not start at zero.

RLinf's ``constant`` scheduler uses factor ``step / W`` while ``step < W`` and steps once per TRAINING step
(``embodied_fsdp_actor_worker.py:695``), so the whole first training step runs at lr 0 for the actor and the value
head (2026-11-05: spatial run1 epoch 1 learned nothing). Here the factor is ``(step + 1) / (W + 1)``: with W = 2 the
first three training steps use 1/3, 2/3 and the full lr. Other scheduler types are passed through unchanged.
"""

from torch.optim.lr_scheduler import LambdaLR


def warmup_factor(step: int, num_warmup_steps: int) -> float:
    if step < num_warmup_steps:
        return (step + 1) / (num_warmup_steps + 1)
    return 1.0


def install() -> None:
    from rlinf.hybrid_engines.fsdp import fsdp_model_manager

    original = fsdp_model_manager.get_lr_scheduler

    def get_lr_scheduler(lr_scheduler, optimizer, num_warmup_steps, *args, last_epoch=-1, **kwargs):
        if lr_scheduler == "constant" and num_warmup_steps > 0:
            return LambdaLR(optimizer, lambda s: warmup_factor(s, num_warmup_steps), last_epoch=last_epoch)
        return original(lr_scheduler, optimizer, num_warmup_steps, *args, last_epoch=last_epoch, **kwargs)

    fsdp_model_manager.get_lr_scheduler = get_lr_scheduler
