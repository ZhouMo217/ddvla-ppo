"""Entry point for E-1 / E0 SFT: runs DDVLA's ``vla-scripts/finetune.py`` unchanged, with two additions.

Environment A only (``third_party/DiscreteDiffusionVLA/.venv``), launched by ``scripts/launch/sft_libero4.sh``.

1. Optional cosine LR schedule. ``finetune.py`` builds its scheduler as
   ``MultiStepLR(optimizer, milestones=[num_steps_before_decay], gamma=0.1)`` (step decay, the official
   OFT/DDVLA recipe). With ``--lr_schedule cosine`` that call returns a LambdaLR instead: linear warmup from
   0 over ``--cosine_warmup_steps`` optimizer steps, then cosine from ``learning_rate`` down to ``--min_lr``
   at ``max_steps``. Default ``--lr_schedule step`` leaves the official behaviour untouched. With cosine,
   keep DDVLA's own ``--lr_warmup_steps`` at 0 (its manual warmup would override the schedule).
2. SwanLab instead of wandb (``wandb.init/log`` calls are forwarded; ``--wandb_entity`` is ignored).
3. A one-line source fix so the E-1 branch (``--use_discrete_diffusion False``) can load the model (see main).
4. With ``FLOW_HEAD=1`` (branch ``flow`` in ``sft_libero4.sh``), the OpenVLA + GR00T flow head from
   ``src/openvla_flow``: the action head class, the flow-matching loss, separate backbone/head
   learning-rate groups, and (with ``--use_lora False``) gradient checkpointing plus a full-model
   saver. ``--use_l1_regression True`` makes finetune.py take its external-action-head path.

The options above are consumed here; every other argument goes to DDVLA's draccus parser.
"""

import math
import os
import sys
import types

DDVLA_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "DiscreteDiffusionVLA")
)


def pop_arg(name: str, default: str) -> str:
    """Remove ``--name value`` or ``--name=value`` from sys.argv and return the value."""
    flag = f"--{name}"
    for i, a in enumerate(sys.argv):
        if a == flag:
            value = sys.argv[i + 1]
            del sys.argv[i : i + 2]
            return value
        if a.startswith(flag + "="):
            del sys.argv[i]
            return a.split("=", 1)[1]
    return default


def peek_arg(name: str, default: str) -> str:
    flag = f"--{name}"
    for i, a in enumerate(sys.argv):
        if a == flag:
            return sys.argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return default


class SwanLabAsWandb:
    """The subset of the wandb API that finetune.py uses: init(entity, project, name) and log(dict, step).

    Logging is best-effort: the cloud call happens on every torchrun rank and has already killed two
    smoke runs (a FileExistsError on ~/.swanlab at import, and a 422 from the project API). Neither
    says anything about the training, so a failure prints once and training continues unlogged.
    """

    def __init__(self, config: dict):
        try:
            import swanlab
        except Exception as exc:  # noqa: BLE001 - logging must not stop training
            print(f"[finetune_entry] swanlab import failed ({exc!r}); continuing without logging", flush=True)
            swanlab = None
        self._swanlab = swanlab
        self._config = config

    def init(self, entity=None, project=None, name=None, **_):
        if self._swanlab is None:
            return
        try:
            self._swanlab.init(project=project, experiment_name=name, config=self._config)
        except Exception as exc:  # noqa: BLE001
            print(f"[finetune_entry] swanlab.init failed ({exc!r}); continuing without logging", flush=True)
            self._swanlab = None

    def log(self, data, step=None, **_):
        if self._swanlab is None:
            return
        try:
            self._swanlab.log(data, step=step)
        except Exception as exc:  # noqa: BLE001
            print(f"[finetune_entry] swanlab.log failed ({exc!r}); logging disabled", flush=True)
            self._swanlab = None


def cosine_lr_factor(base_lr: float, warmup: int, max_steps: int, min_lr: float):
    """LR multiplier per optimizer step: linear warmup to 1, then cosine down to min_lr / base_lr."""
    floor = min_lr / base_lr

    def factor(step: int) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        progress = min((step - warmup) / max(1, max_steps - warmup), 1.0)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


def main() -> None:
    schedule = pop_arg("lr_schedule", "step")
    warmup = int(pop_arg("cosine_warmup_steps", "0"))
    min_lr = float(pop_arg("min_lr", "0"))
    if schedule not in ("step", "cosine"):
        raise SystemExit(f"--lr_schedule must be step or cosine, got {schedule!r}")
    if schedule == "cosine" and int(peek_arg("lr_warmup_steps", "0")) > 0:
        raise SystemExit("with --lr_schedule cosine use --cosine_warmup_steps, not DDVLA's --lr_warmup_steps")
    max_steps = int(peek_arg("max_steps", "200000"))
    base_lr = float(peek_arg("learning_rate", "5e-4"))

    # finetune.py imports `experiments.*` and `prismatic.*` relative to the DDVLA repo root.
    sys.path.insert(0, DDVLA_ROOT)
    path = os.path.join(DDVLA_ROOT, "vla-scripts", "finetune.py")
    src = open(path, encoding="utf-8").read()
    # DDVLA bug: `model_config` is only defined inside `if cfg.use_discrete_diffusion:`, so the E-1 branch
    # (discrete diffusion off) fails at from_pretrained(config=model_config). Define the plain config first;
    # with discrete diffusion on, the branch overwrites it exactly as before.
    anchor = "    if cfg.use_discrete_diffusion:\n        processor.tokenizer.add_special_tokens({'mask_token': '<mask>'})\n"
    assert src.count(anchor) == 1, "finetune.py changed: re-check the model_config patch in sft_finetune_entry.py"
    src = src.replace(
        anchor, "    model_config = AutoConfig.from_pretrained(cfg.vla_path, trust_remote_code=True)\n" + anchor
    )
    # finetune.py only supports LoRA. The flow branch also allows full-parameter training
    # (BACKBONE_LR > 0); that needs this assert gone and a full-model saver (see below).
    use_lora = peek_arg("use_lora", "True").lower() in ("true", "1")
    if os.environ.get("FLOW_HEAD") == "1" and not use_lora:
        assert src.count('    assert cfg.use_lora, "Only LoRA fine-tuning is supported. Please set --use_lora=True!"\n') == 1, (
            "finetune.py changed: re-check the use_lora patch in sft_finetune_entry.py"
        )
        src = src.replace(
            '    assert cfg.use_lora, "Only LoRA fine-tuning is supported. Please set --use_lora=True!"\n', ""
        )
    ft = types.ModuleType("ddvla_finetune")
    ft.__file__ = path
    exec(compile(src, path, "exec"), ft.__dict__)
    ext_config = {"lr_schedule": schedule, "cosine_warmup_steps": warmup, "min_lr": min_lr, "argv": sys.argv[1:]}
    ft.wandb = SwanLabAsWandb(ext_config)

    if schedule == "cosine":
        from torch.optim.lr_scheduler import LambdaLR

        factor = cosine_lr_factor(base_lr, warmup, max_steps, min_lr)

        def cosine_factory(optimizer, milestones=None, gamma=None):
            return LambdaLR(optimizer, factor)

        ft.MultiStepLR = cosine_factory

    if os.environ.get("FLOW_HEAD") == "1":
        # OpenVLA backbone + GR00T flow head (src/openvla_flow). Only the four symbols below change;
        # `--use_l1_regression True` makes finetune.py build/optimize/save our head on its L1 path.
        from openvla_flow import sft as flow_sft

        ft.L1RegressionActionHead = flow_sft.FlowActionHeadSFT
        ft.ProprioProjector = flow_sft.record_module_class(ft.ProprioProjector)
        ft.AdamW = flow_sft.grouped_adamw
        ft.run_forward_pass = flow_sft.run_flow_forward_pass
        if not use_lora:
            ft.save_training_checkpoint = flow_sft.save_checkpoint_full

        # With the VLM frozen only the 180M head trains, so keep its masters and Adam states in
        # fp32 (docs/notes/flow_line.md §8) instead of init_module's bf16 default.
        original_init_module = ft.init_module

        def init_module_fp32_head(module_class, module_name, *args, **kwargs):
            if module_name == "action_head":
                kwargs["to_bf16"] = False
            return original_init_module(module_class, module_name, *args, **kwargs)

        ft.init_module = init_module_fp32_head

        if os.environ.get("GRADIENT_CHECKPOINTING", "1") == "1":
            original_wrap_ddp = ft.wrap_ddp

            def wrap_ddp_with_checkpointing(module, *args, **kwargs):
                # Only the VLA (a HF PreTrainedModel) supports it; the head and projector do not.
                if hasattr(module, "gradient_checkpointing_enable"):
                    module.gradient_checkpointing_enable()
                return original_wrap_ddp(module, *args, **kwargs)

            ft.wrap_ddp = wrap_ddp_with_checkpointing

        print(
            "[finetune_entry] flow head: lr head={} backbone={} proj={} grad_ckpt={}".format(
                os.environ.get("HEAD_LR", base_lr),
                os.environ.get("BACKBONE_LR", "1e-5"),
                os.environ.get("PROJ_LR", "head"),
                os.environ.get("GRADIENT_CHECKPOINTING", "1"),
            ),
            flush=True,
        )

    print(f"[finetune_entry] lr_schedule={schedule} cosine_warmup_steps={warmup} min_lr={min_lr} "
          f"max_steps={max_steps} learning_rate={base_lr}", flush=True)
    ft.finetune()


if __name__ == "__main__":
    main()
