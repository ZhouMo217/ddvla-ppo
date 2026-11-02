"""Diagnostic: dump synced weights on both sides of the actor -> rollout weight sync.

Enabled only when ``DDVLA_SYNC_DUMP_DIR`` is set (installed from ``rlinf_ext.register``). After every
sync, actor rank 0 saves the tensors in ``param_names_need_sync`` (what the patch syncer is supposed
to keep identical) and rollout rank 0 saves the same keys from its own ``hf_model``. Compare offline
with ``scripts/diag/compare_sync_dump.py``. Not for real training runs: it adds a full gather of the
trainable tensors per sync.
"""

import os

import torch


def _out(name: str) -> str:
    d = os.environ["DDVLA_SYNC_DUMP_DIR"]
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def install() -> None:
    from rlinf.utils.utils import materialize_tensor
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    if getattr(EmbodiedFSDPActor, "_ddvla_sync_dump", False):
        return

    orig_actor = EmbodiedFSDPActor.sync_model_to_rollout
    orig_rollout = MultiStepRolloutWorker.sync_model_from_actor

    async def actor_wrapper(self, *args, **kwargs):
        # Dump before the original sync: it may offload the weights to CPU on return, and the weights
        # it sends are exactly the current ones, so the pre-sync state is what the rollout should get.
        if self.enable_offload and self.is_weight_offloaded:
            self.load_param_and_grad(self.device, False)
        n = getattr(self, "_ddvla_dump_n", 0)
        self._ddvla_dump_n = n + 1
        sd = self.get_rollout_state_dict()
        dump = {}
        with torch.no_grad():
            for k in self.param_names_need_sync:
                t = materialize_tensor(sd[k])  # collective for DTensor: every actor rank runs it
                if self._rank == 0:
                    dump[k] = t.detach().to("cpu", copy=True)
        if self._rank == 0:
            torch.save(dump, _out(f"actor_sync{n}.pt"))
        del sd, dump
        return await orig_actor(self, *args, **kwargs)

    async def rollout_wrapper(self, *args, **kwargs):
        out = await orig_rollout(self, *args, **kwargs)
        n = getattr(self, "_ddvla_dump_n", 0)
        self._ddvla_dump_n = n + 1
        if self._rank == 0:
            with torch.no_grad():
                dump = {
                    k: v.detach().to("cpu", copy=True)
                    for k, v in self.hf_model.state_dict().items()
                    if "lora_" in k or "value_head" in k or "proprio" in k
                }
            torch.save(dump, _out(f"rollout_sync{n}.pt"))
        return out

    EmbodiedFSDPActor.sync_model_to_rollout = actor_wrapper
    MultiStepRolloutWorker.sync_model_from_actor = rollout_wrapper
    EmbodiedFSDPActor._ddvla_sync_dump = True
