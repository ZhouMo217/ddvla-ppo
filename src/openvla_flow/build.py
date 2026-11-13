"""RLinf model builder for ``model_type: openvla_flow``.

Loads an SFT checkpoint produced by ``scripts/launch/sft_libero4.sh flow``: the merged OpenVLA
weights plus the side-car ``proprio_projector--*.pt`` and ``action_head--*.pt`` files that DDVLA's
``finetune.py`` saves next to them.
"""

import json
import os

import torch
from omegaconf import DictConfig

from rlinf.utils.logging import get_logger

from ddvla_ppo.policy import _load_component
from openvla_flow.policy import OpenVLAFlowForRLActionPrediction

logger = get_logger()


def build_openvla_flow(cfg: DictConfig, torch_dtype=torch.bfloat16) -> OpenVLAFlowForRLActionPrediction:
    """Build the flow policy from an OpenVLA SFT checkpoint plus its action-head checkpoint."""
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from transformers import AutoConfig

    from rlinf.models.embodiment.openvla_oft.rlinf import get_model_config_and_input_processor

    AutoConfig.register("openvla", OpenVLAConfig)
    config = OpenVLAConfig.from_pretrained(cfg.model_path)
    stats_path = os.path.join(cfg.model_path, "dataset_statistics.json")
    if os.path.isfile(stats_path):
        with open(stats_path) as f:
            config.norm_stats = {**getattr(config, "norm_stats", {}), **json.load(f)}
    for key, value in cfg.items():
        setattr(config, key, value)
    if getattr(config, "value_type", None) is None:
        # ValueHead's output width depends on it; PPO with GAE wants one value per decision.
        config.value_type = "chunk_level"

    model = OpenVLAFlowForRLActionPrediction.from_pretrained(
        cfg.model_path,
        torch_dtype=torch_dtype,
        config=config,
        attn_implementation="sdpa",
        action_dim=cfg.action_dim,
        num_action_chunks=cfg.num_action_chunks,
        add_value_head=cfg.add_value_head,
        max_prompt_length=cfg.max_prompt_length,
        num_denoise_steps=cfg.get("denoise_steps", 4),
        noise_method=cfg.get("noise_method", "reinflow"),
        noise_logvar_range=tuple(cfg.get("noise_logvar_range", (0.08, 0.16))),
        noise_hidden_dims=tuple(cfg.get("noise_hidden_dims", (128, 64))),
        head_hidden_size=cfg.get("head_hidden_size", 1024),
        head_num_layers=cfg.get("head_num_layers", 16),
        head_dropout=cfg.get("head_dropout", 0.2),
        head_num_target_vision_tokens=cfg.get("head_num_target_vision_tokens", 32),
        head_state_dim=cfg.get("head_state_dim", None),
        use_proprio=cfg.get("use_proprio", True),
        proprio_dim=cfg.get("proprio_dim", 8),
        image_preprocess=cfg.get("image_preprocess", "rlinf"),
        unnorm_by_task=cfg.get("unnorm_by_task", False),
        detach_critic_input=cfg.get("detach_critic_input", False),
        logprob_scale=cfg.get("logprob_scale", 1.0),
        joint_logprob=cfg.get("joint_logprob", False),
    )
    attn = model.language_model.config._attn_implementation
    assert attn == "sdpa", f"expected sdpa attention for the prefix forward, found {attn!r}"
    model.vision_backbone.set_num_images_in_input(cfg.get("num_images_in_input", 2))

    if model.proprio_projector is not None:
        state = _load_component(cfg.model_path, cfg, "proprio_projector")
        if state is not None:
            model.proprio_projector.load_state_dict(state)
        elif cfg.get("allow_random_proprio_projector", False):
            logger.warning(f"No proprio_projector checkpoint in {cfg.model_path}; using a random initialization.")
        else:
            raise FileNotFoundError(
                f"expected a proprio_projector*checkpoint.pt in {cfg.model_path} or model.proprio_projector_path"
            )

    head_state = _load_component(cfg.model_path, cfg, "action_head")
    if head_state is not None:
        model.flow_head.load_state_dict(head_state, strict=True)
    elif cfg.get("allow_random_action_head", False):
        logger.warning(f"No action_head checkpoint in {cfg.model_path}; using a random initialization.")
    else:
        raise FileNotFoundError(
            f"expected an action_head*checkpoint.pt in {cfg.model_path} or model.action_head_path"
        )

    if cfg.get("train_expert_only", False):
        frozen = model.freeze_vlm()
        logger.info(
            "openvla_flow: train_expert_only=True; froze %d parameter tensors "
            "(vision backbone + language model + proprio projector); the flow head, "
            "the noise net and the value head keep training",
            frozen,
        )

    model.to(torch_dtype)
    model_config, input_processor = get_model_config_and_input_processor(cfg)
    model.setup_config_and_processor(model_config, input_processor)
    return model
