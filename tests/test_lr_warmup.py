import torch

from ddvla_ppo.lr_warmup import install, warmup_factor


def test_warmup_factor_starts_above_zero():
    assert [round(warmup_factor(s, 2), 4) for s in range(4)] == [0.3333, 0.6667, 1.0, 1.0]
    assert warmup_factor(0, 0) == 1.0


def test_installed_scheduler_steps_lr():
    install()
    from rlinf.hybrid_engines.fsdp import fsdp_model_manager

    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=6e-6)
    sched = fsdp_model_manager.get_lr_scheduler(
        lr_scheduler="constant", optimizer=opt, num_warmup_steps=2, num_training_steps=0,
        num_cycles=0.5, min_lr=0.0, min_lr_rate=None, last_epoch=-1,
    )
    lrs = []
    for _ in range(3):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert [round(x / 6e-6, 4) for x in lrs] == [0.3333, 0.6667, 1.0]
