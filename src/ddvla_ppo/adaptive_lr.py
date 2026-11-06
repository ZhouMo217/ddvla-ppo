"""KL-adaptive actor learning rate for RLinf embodied PPO (``actor.optim.adaptive_lr``).

Why (2026-11-05, spatial run2): with a constant lr the policy change caused by ONE update kept growing from epoch
to epoch (|ratio-1| after one update 0.105 -> 0.150 -> 0.197 at lr 1e-6, end of epoch 0.14 -> 0.21 -> 0.35) while
the value function learned (explained variance -0.76 -> 0.23); at 5e-6 run1 diverged within an epoch. A fixed lr
that is safe early is too large later, so the lr follows the measured step size instead (as RSL-RL's adaptive
schedule does with the KL).

After each training step, ``actor/ratio_abs`` (mean |ratio-1| over the step's micro-batches, already all-reduced so
every rank decides the same) is compared with ``target``: above ``target * band`` the actor lr is divided by
``factor``, below ``target / band`` multiplied by it, clamped to [min_lr, max_lr]. The value-head group is left
alone. ``LambdaLR`` rewrites each group's lr from ``base_lrs`` at every scheduler step, so both are updated.

Config::

    actor.optim.adaptive_lr: {target: 0.08, band: 1.5, factor: 1.5, min_lr: 1.0e-8, max_lr: 2.0e-6,
                              lr_from_config_on_start: False}

``lr_from_config_on_start`` sets the actor lr to ``actor.optim.lr`` before the first update of this process, so a
run resumed from a checkpoint (whose optimizer state carries the old lr) can start from a new lr.
"""

from typing import Optional


def next_lr(lr: float, ratio_abs: float, target: float, band: float, factor: float, min_lr: float, max_lr: float) -> float:
    if ratio_abs > target * band:
        lr = lr / factor
    elif ratio_abs < target / band:
        lr = lr * factor
    return min(max(lr, min_lr), max_lr)


def _actor_group_ids(worker) -> range:
    # build_optimizer appends the value-head group last when the model has one.
    n = len(worker.optimizer.param_groups)
    has_value_head = worker._cfg.model.get("add_value_head", False)
    return range(n - 1) if has_value_head and n > 1 else range(n)


def _set_actor_lr(worker, lr: float) -> None:
    for i in _actor_group_ids(worker):
        worker.optimizer.param_groups[i]["lr"] = lr
        if worker.lr_scheduler is not None and hasattr(worker.lr_scheduler, "base_lrs"):
            worker.lr_scheduler.base_lrs[i] = lr


def _actor_lr(worker) -> float:
    return worker.optimizer.param_groups[_actor_group_ids(worker)[0]]["lr"]


def install() -> None:
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

    if getattr(EmbodiedFSDPActor.run_training, "_ddvla_adaptive_lr", False):
        return
    original = EmbodiedFSDPActor.run_training

    def run_training(self):
        cfg: Optional[dict] = self.cfg.actor.optim.get("adaptive_lr", None)
        if cfg and cfg.get("lr_from_config_on_start", False) and not getattr(self, "_ddvla_lr_started", False):
            _set_actor_lr(self, float(self.cfg.actor.optim.lr))
        self._ddvla_lr_started = True
        metrics = original(self)
        in_critic_warmup = self.critic_warmup_steps > 0
        # enabled: False keeps lr_from_config_on_start (force the configured lr on resume) but stops adapting; used
        # after the bf16 noise-floor finding (scripts/diag/bf16_noise_floor.py), where ratio_abs mostly measures noise.
        if cfg and cfg.get("enabled", True) and metrics and "actor/ratio_abs" in metrics and not in_critic_warmup:
            lr = next_lr(
                _actor_lr(self),
                float(metrics["actor/ratio_abs"]),
                target=float(cfg.get("target", 0.08)),
                band=float(cfg.get("band", 1.5)),
                factor=float(cfg.get("factor", 1.5)),
                min_lr=float(cfg.get("min_lr", 1e-8)),
                max_lr=float(cfg.get("max_lr", 2e-6)),
            )
            _set_actor_lr(self, lr)
            metrics["actor/next_lr"] = lr
        return metrics

    run_training._ddvla_adaptive_lr = True
    EmbodiedFSDPActor.run_training = run_training
