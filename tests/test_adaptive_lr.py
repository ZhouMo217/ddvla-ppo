import types

import torch
from omegaconf import OmegaConf

from ddvla_ppo.adaptive_lr import _set_actor_lr, next_lr


def test_next_lr_band_and_clamp():
    kw = dict(target=0.08, band=1.5, factor=1.5, min_lr=1e-8, max_lr=2e-6)
    assert next_lr(1e-6, 0.21, **kw) == 1e-6 / 1.5  # run2 epoch 3 -> decrease
    assert next_lr(1e-6, 0.09, **kw) == 1e-6  # inside [0.053, 0.12] -> keep
    assert next_lr(1e-6, 0.03, **kw) == 1.5e-6
    assert next_lr(1.9e-6, 0.0, **kw) == 2e-6  # clamped
    assert next_lr(1e-8, 0.5, **kw) == 1e-8


def test_set_actor_lr_leaves_value_head_and_updates_base_lrs():
    actor_p, critic_p = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{"params": [actor_p], "lr": 1e-6}, {"params": [critic_p], "lr": 2e-3}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    worker = types.SimpleNamespace(optimizer=opt, lr_scheduler=sched, _cfg=OmegaConf.create({"model": {"add_value_head": True}}))
    _set_actor_lr(worker, 4e-7)
    opt.step()
    sched.step()  # LambdaLR rewrites lr from base_lrs: the new value must survive
    assert opt.param_groups[0]["lr"] == 4e-7
    assert opt.param_groups[1]["lr"] == 2e-3
