"""Load ``runner.ckpt_path`` with ``torch.load(mmap=True)`` in evaluation workers (``DDVLA_EVAL_MMAP_LOAD=1``).

RLinf's rollout worker does ``torch.load(cfg.runner.ckpt_path)`` in every worker. A full-parameter fp32 PPO checkpoint
is 30 GB, so 8 workers held 240 GB of host RAM at once; next to a running fp32 training (CPU offload) that pushed the
node over Ray's 95% memory threshold and Ray killed the evaluation's workers (2026-11-05 21:40). With mmap the
workers share the file's page cache and copy tensor by tensor into the bf16 model in ``load_state_dict``.
"""

import torch


def install() -> None:
    if getattr(torch.load, "_ddvla_mmap", False):
        return
    original = torch.load

    def load(f, *args, **kwargs):
        if isinstance(f, (str, bytes)) or hasattr(f, "__fspath__"):
            kwargs.setdefault("mmap", True)
            kwargs.setdefault("map_location", "cpu")
        return original(f, *args, **kwargs)

    load._ddvla_mmap = True
    torch.load = load
