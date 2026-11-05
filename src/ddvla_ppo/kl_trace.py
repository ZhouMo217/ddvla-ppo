"""Diagnostic: approx_kl of every actor micro-batch (enabled when ``DDVLA_KL_TRACE_DIR`` is set).

RLinf logs only the mean over a training step. Within a step the rollout data is split into
mini-batches that update the policy one after another, so mini-batch 0 is evaluated with exactly the
parameters that produced the rollout log-probs: its ratio must be 1 unless the two sides compute
log-probs differently. Later mini-batches measure how far the earlier updates moved the policy.

Each actor rank appends JSON lines ``{rank, global_step, minibatch, micro, approx_kl, ratio_abs,
clip_fraction}`` to ``<dir>/kl-rank<r>.jsonl``.
"""

import json
import os


def install() -> None:
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

    if getattr(EmbodiedFSDPActor, "_ddvla_kl_trace", False):
        return
    out_dir = os.environ["DDVLA_KL_TRACE_DIR"]
    orig_micro = EmbodiedFSDPActor.train_micro_batch
    orig_opt = EmbodiedFSDPActor.optimizer_step
    orig_run = EmbodiedFSDPActor.run_training

    def run_training(self, *args, **kwargs):
        self._ddvla_mb = 0
        self._ddvla_micro = 0
        return orig_run(self, *args, **kwargs)

    def optimizer_step(self, *args, **kwargs):
        out = orig_opt(self, *args, **kwargs)
        self._ddvla_mb = getattr(self, "_ddvla_mb", 0) + 1
        self._ddvla_micro = 0
        return out

    def train_micro_batch(self, micro_batch, metrics, *, is_last):
        out = orig_micro(self, micro_batch, metrics, is_last=is_last)
        row = {
            "rank": self._rank,
            "global_step": int(getattr(self, "version", -1)),
            "minibatch": getattr(self, "_ddvla_mb", 0),
            "micro": getattr(self, "_ddvla_micro", 0),
        }
        for key in ("actor/approx_kl", "actor/ratio_abs", "actor/clip_fraction"):
            values = metrics.get(key)
            if values:
                v = values[-1]
                row[key.split("/")[1]] = float(v.item() if hasattr(v, "item") else v)
        self._ddvla_micro = row["micro"] + 1
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"kl-rank{self._rank}.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        return out

    EmbodiedFSDPActor.run_training = run_training
    EmbodiedFSDPActor.optimizer_step = optimizer_step
    EmbodiedFSDPActor.train_micro_batch = train_micro_batch
    EmbodiedFSDPActor._ddvla_kl_trace = True
