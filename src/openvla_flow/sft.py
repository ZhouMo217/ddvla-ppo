"""Environment-A SFT glue: train the flow head through DDVLA's ``vla-scripts/finetune.py``.

``scripts/launch/sft_finetune_entry.py`` execs ``finetune.py`` into a throw-away module and then
replaces four of its globals before calling ``finetune()``:

- ``L1RegressionActionHead`` -> :class:`FlowActionHeadSFT` (so the generic ``init_module`` path
  builds, checkpoints and optimizes our head);
- ``ProprioProjector`` -> a subclass that records its parameter ids, so :func:`grouped_adamw`
  can put backbone, head and projector in separate learning-rate groups;
- ``run_forward_pass`` -> :func:`run_flow_forward_pass` (flow-matching MSE on the prefix hidden
  states instead of L1 on the action positions);
- ``AdamW`` -> :func:`grouped_adamw`.

This module imports only torch and ``openvla_flow.head``, so it works inside environment A.
"""

import contextlib
import os
from pathlib import Path

import torch

from openvla_flow.head import FlowActionHead, FlowHeadConfig

#: parameter ids per group, filled when the modules are constructed (see ``record_module``).
_PARAM_IDS: dict[str, set[int]] = {"head": set(), "proprio": set()}


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def head_config(input_dim: int, action_dim: int) -> FlowHeadConfig:
    """Head shape shared with the RL policy; only the doc-mentioned knobs are overridable."""
    return FlowHeadConfig(
        input_dim=input_dim,
        action_dim=action_dim,
        action_horizon=int(os.environ.get("FLOW_ACTION_HORIZON", "8")),
        state_dim=int(os.environ.get("FLOW_STATE_DIM", "8")),
        num_inference_timesteps=int(os.environ.get("FLOW_DENOISE_STEPS", "4")),
    )


class FlowActionHeadSFT(FlowActionHead):
    """``FlowActionHead`` with the ``(input_dim, hidden_dim, action_dim)`` constructor ``init_module`` uses."""

    def __init__(self, input_dim: int, hidden_dim: int, action_dim: int):
        super().__init__(head_config(input_dim, action_dim))
        _PARAM_IDS["head"].update(id(p) for p in self.parameters())


def record_module_class(cls):
    """Subclass ``cls`` so its parameters are tagged as the projector group."""

    class Recorded(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _PARAM_IDS["proprio"].update(id(p) for p in self.parameters())

    Recorded.__name__ = f"Recorded{cls.__name__}"
    Recorded.__qualname__ = Recorded.__name__
    return Recorded


def grouped_adamw(params, lr, **kwargs):
    """AdamW with separate learning rates for backbone, action head and proprio projector.

    ``lr`` is the head rate (finetune.py's ``--learning_rate``); the backbone and projector rates
    come from ``BACKBONE_LR`` / ``PROJ_LR``.
    """
    head_lr = _env_float("HEAD_LR", lr)
    backbone_lr = _env_float("BACKBONE_LR", 1e-5)
    proj_lr = _env_float("PROJ_LR", head_lr)
    groups: dict[str, list] = {"backbone": [], "head": [], "proprio": []}
    for param in params:
        if id(param) in _PARAM_IDS["head"]:
            groups["head"].append(param)
        elif id(param) in _PARAM_IDS["proprio"]:
            groups["proprio"].append(param)
        else:
            groups["backbone"].append(param)
    rates = {"backbone": backbone_lr, "head": head_lr, "proprio": proj_lr}
    param_groups = [{"params": p, "lr": rates[name]} for name, p in groups.items() if p]
    if not param_groups:
        raise ValueError("grouped_adamw received no parameters")
    return torch.optim.AdamW(param_groups, **kwargs)


def run_flow_forward_pass(
    vla,
    action_head,
    noisy_action_projector,
    proprio_projector,
    batch,
    action_tokenizer,
    device_id,
    use_l1_regression,
    use_diffusion,
    use_proprio,
    use_film,
    num_patches,
    compute_diffusion_l1=False,
    num_diffusion_steps_train=None,
    use_discrete_diffusion=False,
):
    """Flow-matching loss on the LLM prefix hidden states.

    The LLM input is the ordinary SFT sequence ``[BOS, patches(+proprio), prompt, action slots,
    STOP]``; the action slots are zero embeddings (the OFT branch), so the prefix hidden states do
    not depend on the ground-truth tokens. The head sees the same prefix the RL policy will build.
    """
    head = action_head.module if hasattr(action_head, "module") else action_head
    action_len = head.action_horizon * head.action_dim
    actions = batch["actions"].to(device_id)
    backbone_lr = _env_float("BACKBONE_LR", 1e-5)
    # BACKBONE_LR=0 is the head-only smoke: the VLM forward runs without grad, the head still trains.
    backbone_context = torch.no_grad() if backbone_lr == 0 else contextlib.nullcontext()

    with backbone_context, torch.autocast("cuda", dtype=torch.bfloat16):
        output = vla(
            input_ids=batch["input_ids"].to(device_id),
            attention_mask=batch["attention_mask"].to(device_id),
            pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device_id),
            labels=batch["labels"],
            output_hidden_states=True,
            proprio=batch["proprio"] if use_proprio else None,
            proprio_projector=proprio_projector if use_proprio else None,
            use_film=use_film,
        )

    hidden = output.hidden_states[-1]
    prefix_len = hidden.shape[1] - action_len - 1  # drop action slots and STOP
    vl_embs = hidden[:, :prefix_len]
    attention = batch["attention_mask"].to(device_id)
    patch_mask = torch.ones(
        (attention.shape[0], num_patches), dtype=attention.dtype, device=attention.device
    )
    prefix_mask = torch.cat([attention[:, :1], patch_mask, attention[:, 1:]], dim=1)[:, :prefix_len].bool()
    state = batch["proprio"].to(device_id) if use_proprio else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, mse = head.flow_loss(vl_embs, actions, state, prefix_mask)

    return loss, {"loss_value": loss.detach().item(), "flow_mse": mse.item()}


def save_checkpoint_full(
    cfg,
    run_dir,
    log_step,
    vla,
    processor,
    proprio_projector,
    noisy_action_projector,
    action_head,
    train_dataset,
    distributed_state,
):
    """Full-parameter replacement for ``finetune.py``'s ``save_training_checkpoint``.

    The original writes a LoRA adapter under ``lora_adapter/`` and then merges it into the
    checkpoint directory; with ``--use_lora False`` it would write the whole model into
    ``lora_adapter/`` and never produce a top-level checkpoint. This writes the full model (which
    RLinf's builder loads) plus the side-car projector and action-head state dicts.
    """
    import torch.distributed as dist
    from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

    if cfg.save_latest_checkpoint_only:
        checkpoint_dir = Path(run_dir)
        suffix = "latest_checkpoint.pt"
    else:
        checkpoint_dir = Path(f"{run_dir}--{log_step}_chkpt")
        suffix = f"{log_step}_checkpoint.pt"

    if distributed_state.is_main_process:
        os.makedirs(checkpoint_dir, exist_ok=True)
        save_dataset_statistics(train_dataset.dataset_statistics, checkpoint_dir)
        processor.save_pretrained(checkpoint_dir)
        vla.module.save_pretrained(checkpoint_dir)
        if cfg.use_proprio and proprio_projector is not None:
            torch.save(proprio_projector.state_dict(), checkpoint_dir / f"proprio_projector--{suffix}")
        if (cfg.use_l1_regression or cfg.use_diffusion) and action_head is not None:
            torch.save(action_head.state_dict(), checkpoint_dir / f"action_head--{suffix}")
    dist.barrier()
