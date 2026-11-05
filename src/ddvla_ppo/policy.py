"""RLinf policy for DDVLA: masked discrete-diffusion action decoding with path log-probs.

Built on RLinf's ``OpenVLAOFTForRLActionPrediction`` for observation preprocessing (images, left
padded prompt) and action unnormalization; DDVLA shares OpenVLA-OFT's architecture and differs only in
how the 56 action tokens are generated. Compared with the OFT policy this class:

- feeds ``<mask>`` / already-fixed token embeddings at action positions instead of zeros, and keeps
  the trailing STOP token in the sequence, both as DDVLA does at SFT and inference time
  (``action_input=zeros`` instead zeroes the still-masked positions as OpenVLA-OFT's discrete-token SFT
  does; with ``num_denoise_steps=1`` and greedy decoding this evaluates the E-1 checkpoint);
- appends DDVLA's projected proprio token after the vision patches;
- optionally preprocesses camera images as DDVLA's evaluation does (``image_preprocess=ddvla``);
  the default keeps RLinf's processor, which assumes SFT without random-crop augmentation;
- decodes with ``ddvla_ppo.decoding`` and returns per-position log-probs that RLinf sums per decision
  under ``algorithm.logprob_type: chunk_level``;
- records the sampling temperature in ``forward_inputs`` because RLinf only forwards it to the actor
  for its built-in OpenVLA model types;
- applies LIBERO's gripper convention itself, since RLinf's ``prepare_actions`` only does so for
  built-in OpenVLA types.
"""

import dataclasses
import glob
import json
import os
from typing import Any, Optional

import numpy as np
import torch
from omegaconf import DictConfig
from prismatic.models.projectors import ProprioProjector
from prismatic.vla.constants import STOP_INDEX

from rlinf.models.embodiment.openvla_oft.rlinf.openvla_oft_action_model import (
    OpenVLAOFTForRLActionPrediction,
)
from rlinf.utils.logging import get_logger

from ddvla_ppo.decoding import DecodeConfig, decode, recompute_logprobs
from ddvla_ppo.image_preprocess import ddvla_preprocess

logger = get_logger()

#: Token id the OpenVLA tokenizer gives the trailing space of the prompt ("...Out: ").
PROMPT_END_TOKEN_ID = 29871


def to_libero_gripper(actions: np.ndarray) -> np.ndarray:
    """Map the gripper from the dataset convention (0 close, 1 open) to LIBERO (+1 close, -1 open).

    Same as DDVLA's ``normalize_gripper_action(binarize=True)`` followed by ``invert_gripper_action``.
    """
    actions = actions.copy()
    actions[..., -1] = -np.sign(2.0 * actions[..., -1] - 1.0)
    return actions


def normalize_proprio(proprio: np.ndarray, norm_stats: dict[str, Any]) -> np.ndarray:
    """DDVLA's ``bounds_q99`` proprio normalization to ``[-1, 1]``, clipped."""
    mask = np.asarray(norm_stats.get("mask", np.ones_like(norm_stats["q01"], dtype=bool)))
    high, low = np.asarray(norm_stats["q99"]), np.asarray(norm_stats["q01"])
    normalized = np.where(mask, 2 * (proprio - low) / (high - low + 1e-8) - 1, proprio)
    return np.clip(normalized, -1.0, 1.0)


@dataclasses.dataclass
class _Context:
    """Per-observation tensors shared by every denoising step."""

    prefix_embeddings: torch.Tensor  # [B, 1 + patches + prompt - 1, D]
    stop_embeddings: torch.Tensor  # [B, 1, D]
    attention_mask: torch.Tensor  # [B, S] over the full multimodal sequence
    position_ids: torch.Tensor  # [B, S]
    action_start: int  # index of the first action token in the multimodal sequence


class DDVLAForRLActionPrediction(OpenVLAOFTForRLActionPrediction):
    def __init__(
        self,
        config,
        action_dim: int,
        num_action_chunks: int,
        add_value_head: bool,
        max_prompt_length: int,
        num_denoise_steps: int = 2,
        action_vocab_only: bool = True,
        choice_temperature: float = 1.0,
        use_proprio: bool = True,
        proprio_dim: int = 8,
        image_preprocess: str = "rlinf",
        action_input: str = "mask",
        unnorm_by_task: bool = False,
        detach_critic_input: bool = False,
    ) -> None:
        super().__init__(config, action_dim, num_action_chunks, add_value_head, max_prompt_length)
        self.proprio_projector = ProprioProjector(llm_dim=self.llm_dim, proprio_dim=proprio_dim) if use_proprio else None
        self._num_denoise_steps = num_denoise_steps
        self._action_vocab_only = action_vocab_only
        self._choice_temperature = choice_temperature
        assert image_preprocess in ("ddvla", "rlinf"), (
            f"expected image_preprocess 'ddvla' or 'rlinf', found {image_preprocess!r}"
        )
        self._image_preprocess = image_preprocess
        assert action_input in ("mask", "zeros"), f"expected action_input 'mask' or 'zeros', found {action_input!r}"
        self._action_input = action_input
        # Joint multi-suite training: pick each sample's normalization statistics by its task's suite.
        self._unnorm_by_task = unnorm_by_task
        # True: the value loss trains only the value head; its gradient does not reach the shared backbone
        # (RLinf libero_spatial_ppo_openpi.yaml sets openpi.detach_critic_input True for full-param PPO).
        self._detach_critic_input = detach_critic_input
        self.decode_cfg: Optional[DecodeConfig] = None

    def setup_config_and_processor(self, model_config, input_processor):
        super().setup_config_and_processor(model_config, input_processor)
        self.decode_cfg = DecodeConfig(
            num_steps=self._num_denoise_steps,
            vocab_size=self.vocab_size,
            n_action_bins=self.config.n_action_bins,
            mask_token_id=self.config.mask_token_id,
            action_vocab_only=self._action_vocab_only,
            choice_temperature=self._choice_temperature,
        )

    def _values(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.value_head(hidden.detach() if self._detach_critic_input else hidden)

    @property
    def action_length(self) -> int:
        return self.action_dim * self.num_action_chunks

    # ------------------------------------------------------------------ inputs

    def _camera_images(self, images: torch.Tensor) -> torch.Tensor:
        """``[B, (N,) H, W, 3]`` uint8 env images to ``[B, N, 3, h, w]`` processor inputs."""
        images = images.unsqueeze(1) if images.ndim == 4 else images
        if self._image_preprocess == "ddvla":
            b, n = images.shape[:2]
            flat = images.reshape(b * n, *images.shape[2:]).cpu().numpy()
            processed = ddvla_preprocess(flat)
            images = torch.from_numpy(processed).reshape(b, n, *processed.shape[1:])
        return images.permute(0, 1, 4, 2, 3)

    def _prepare_inputs(self, env_obs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Turn RLinf env observations into model inputs (OFT policy preprocessing, optionally DDVLA's image transform)."""
        task_descriptions = [f"In: What action should the robot take to {t.lower()}?\nOut: " for t in env_obs["task_descriptions"]]
        images = [self._camera_images(env_obs["main_images"])]  # [B, 1, C, H, W]
        if self.vision_backbone.get_num_images_in_input() > 1:
            wrist = self._camera_images(env_obs["wrist_images"])
            images.extend(wrist[:, i] for i in range(wrist.shape[1]))

        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        primary = images.pop(0)
        inputs = self.input_processor(
            text=task_descriptions,
            images={"images": primary},
            proprio_states=env_obs["states"],
            padding="max_length",
            max_length=self.max_prompt_length,
        )
        pixel_values = [inputs["pixel_values"]]
        for image in images:
            extra = self.input_processor(
                text=task_descriptions,
                images={"images": image.unsqueeze(1)},
                proprio_states=env_obs["states"],
                padding="max_length",
                max_length=self.max_prompt_length,
            )
            pixel_values.append(extra["pixel_values"])
        pixel_values = torch.cat(pixel_values, dim=1).to(device=device, dtype=dtype)
        b, n, c, h, w = pixel_values.shape

        prepared = {
            "input_ids": inputs["input_ids"].to(device=device, dtype=torch.long),
            "attention_mask": inputs["attention_mask"].to(device=device, dtype=torch.bool),
            "pixel_values": pixel_values.reshape(b, n * c, h, w),
        }
        if self.proprio_projector is not None:
            states = env_obs["states"]
            states = states.cpu().numpy() if torch.is_tensor(states) else np.asarray(states)
            proprio = np.empty_like(states, dtype=np.float64)
            for key, idx in self._group_by_unnorm_key(env_obs["task_descriptions"]):
                proprio[idx] = normalize_proprio(states[idx], self.norm_stats[key]["proprio"])
            prepared["proprio"] = torch.as_tensor(proprio, dtype=torch.float32, device=device)
        return prepared

    def _encode_context(self, input_ids, attention_mask, pixel_values, proprio=None) -> _Context:
        """Embed everything except the action tokens; reused across denoising steps."""
        assert torch.all(input_ids[:, 0] == 1), "expected BOS (id 1) at position 0"
        assert torch.all(input_ids[:, -1] == PROMPT_END_TOKEN_ID), (
            f"expected the prompt to end with token {PROMPT_END_TOKEN_ID}, found {input_ids[:, -1].tolist()}"
        )
        embed = self.get_input_embeddings()
        text = embed(input_ids)  # [B, P, D]
        patches = self._process_vision_features(pixel_values, None, use_film=False)
        if self.proprio_projector is not None:
            assert proprio is not None, "this policy was built with use_proprio=True but received no proprio"
            patches = self._process_proprio_features(patches, proprio.to(patches.dtype), self.proprio_projector)

        batch = input_ids.shape[0]
        prefix = torch.cat([text[:, :1], patches, text[:, 1:]], dim=1)
        stop = embed(torch.full((batch, 1), STOP_INDEX, dtype=torch.long, device=input_ids.device))
        mask = torch.cat(
            [
                attention_mask[:, :1].bool(),
                torch.ones(batch, patches.shape[1], dtype=torch.bool, device=input_ids.device),
                attention_mask[:, 1:].bool(),
                torch.ones(batch, self.action_length + 1, dtype=torch.bool, device=input_ids.device),
            ],
            dim=1,
        )
        return _Context(
            prefix_embeddings=prefix,
            stop_embeddings=stop,
            attention_mask=mask,
            position_ids=mask.long().cumsum(dim=1) - 1,
            action_start=prefix.shape[1],
        )

    def _logits_fn(self, ctx: _Context, use_cache: Optional[bool] = None):
        """Build ``decoding.LogitsFn`` for one batch of observations.

        Logits at index ``i`` predict the token at ``i + 1`` (DDVLA's SFT labels are shifted the same
        way), so the 56 action logits start one position before the first action token. The value head
        reads the hidden state at that same position, which in the first, fully masked step depends on
        the observation only.
        """
        start = ctx.action_start - 1

        def logits_fn(action_tokens: torch.Tensor):
            action_embeddings = self.get_input_embeddings()(action_tokens)
            if self._action_input == "zeros":
                # OpenVLA-OFT discrete SFT zeroes the action-token inputs (the STOP token is kept).
                known = (action_tokens != self.config.mask_token_id).unsqueeze(-1)
                action_embeddings = action_embeddings * known.to(action_embeddings.dtype)
            embeddings = torch.cat([ctx.prefix_embeddings, action_embeddings, ctx.stop_embeddings], dim=1)
            out = self.language_model(
                input_ids=None,
                attention_mask=ctx.attention_mask,
                position_ids=ctx.position_ids,
                past_key_values=None,
                inputs_embeds=embeddings,
                labels=None,
                use_cache=use_cache,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            logits = out.logits[:, start : start + self.action_length]
            return logits, out.hidden_states[-1][:, start]

        return logits_fn

    def _group_by_unnorm_key(self, task_descriptions) -> list[tuple[str, np.ndarray]]:
        """``(unnorm_key, sample indices)`` groups: one group with ``unnorm_key`` unless ``unnorm_by_task``."""
        n = len(task_descriptions)
        if not self._unnorm_by_task:
            return [(self.unnorm_key, np.arange(n))]
        from ddvla_ppo.libero_suites import suite_of_instruction

        keys = np.array([f"{suite_of_instruction(t)}_no_noops" for t in task_descriptions])
        return [(k, np.flatnonzero(keys == k)) for k in dict.fromkeys(keys)]

    def _tokens_to_env_actions(self, tokens: torch.Tensor, task_descriptions=None) -> torch.Tensor:
        """``[B, 56]`` action token ids to ``[B, chunks, dim]`` LIBERO actions."""
        discretized = self.vocab_size - tokens.cpu().numpy()
        discretized = np.clip(discretized - 1, a_min=0, a_max=self.bin_centers.shape[0] - 1)
        normalized = self.bin_centers[discretized].reshape(len(tokens), -1, self.action_dim)
        actions = np.empty_like(normalized)
        groups = self._group_by_unnorm_key(task_descriptions if task_descriptions is not None else [None] * len(tokens))
        for key, idx in groups:
            actions[idx] = self._unnormalize_actions(normalized[idx].reshape(-1, self.action_dim), key).reshape(
                len(idx), -1, self.action_dim
            )
        actions = to_libero_gripper(actions)
        return torch.as_tensor(actions.reshape(-1, self.num_action_chunks, self.action_dim), dtype=torch.float32)

    # ----------------------------------------------------------------- rollout

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        calculate_logprobs: bool = True,
        calculate_values: bool = True,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_k: int = -1,
        top_p: float = 1.0,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        assert top_k <= 0 and top_p >= 1.0, f"top-k/top-p truncation is not supported, found top_k={top_k}, top_p={top_p}"
        inputs = self._prepare_inputs(env_obs)
        ctx = self._encode_context(**inputs)
        # do_sample=False (RLinf eval with temperature_eval <= 0) decodes greedily. RLinf still passes that
        # non-positive temperature, so scale logits by 1 instead (argmax is unchanged, log-probs stay finite).
        if not do_sample:
            temperature = 1.0
        cfg = dataclasses.replace(self.decode_cfg, temperature=float(temperature), greedy=not do_sample)
        batch = inputs["input_ids"].shape[0]
        out = decode(self._logits_fn(ctx), batch, self.action_length, cfg, device=inputs["input_ids"].device)

        if hasattr(self, "value_head") and calculate_values:
            values = self._values(out.first_aux)
        else:
            values = torch.zeros(batch, 1, device=out.logprobs.device)

        forward_inputs = dict(inputs)
        forward_inputs.update(
            action_tokens=out.tokens,
            fixed_step=out.fixed_step,
            temperature=torch.full((batch,), float(temperature), dtype=torch.float32, device=out.tokens.device),
        )
        result = {"prev_logprobs": out.logprobs, "prev_values": values, "forward_inputs": forward_inputs}
        return self._tokens_to_env_actions(out.tokens, env_obs["task_descriptions"]), result

    # ------------------------------------------------------------------- train

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        compute_logprobs: bool = False,
        compute_entropy: bool = False,
        compute_values: bool = False,
        use_cache: Optional[bool] = None,
        **kwargs,
    ) -> dict[str, Optional[torch.Tensor]]:
        temperature = forward_inputs["temperature"].unique()
        assert temperature.numel() == 1, f"expected one sampling temperature per micro-batch, found {temperature.tolist()}"
        cfg = dataclasses.replace(self.decode_cfg, temperature=float(temperature.item()))
        ctx = self._encode_context(
            forward_inputs["input_ids"],
            forward_inputs["attention_mask"],
            forward_inputs["pixel_values"],
            forward_inputs.get("proprio"),
        )
        logits_fn = self._logits_fn(ctx, use_cache=use_cache)
        tokens, fixed_step = forward_inputs["action_tokens"], forward_inputs["fixed_step"]

        if compute_logprobs or compute_entropy:
            logprobs, first_hidden, entropy = recompute_logprobs(
                logits_fn, tokens, fixed_step, cfg, return_entropy=compute_entropy
            )
        else:
            # Values need only the first, fully masked step.
            _, first_hidden = logits_fn(torch.full_like(tokens, cfg.mask_token_id))
            logprobs, entropy = None, None

        values = self._values(first_hidden) if hasattr(self, "value_head") and compute_values else None
        return {"logprobs": logprobs if compute_logprobs else None, "entropy": entropy, "values": values}


def _load_component(model_path: str, cfg: DictConfig, name: str) -> Optional[dict[str, torch.Tensor]]:
    """Find and load DDVLA's ``<name>--<step>_checkpoint.pt`` saved next to the merged weights."""
    path = cfg.get(f"{name}_path", None)
    if path is None:
        matches = sorted(glob.glob(os.path.join(model_path, f"{name}*checkpoint.pt")))
        if len(matches) > 1:
            raise ValueError(f"expected at most one {name} checkpoint in {model_path}, found {matches}")
        path = matches[0] if matches else None
    if path is None:
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {k.removeprefix("module."): v for k, v in state.items()}


def build_ddvla(cfg: DictConfig, torch_dtype=torch.bfloat16) -> DDVLAForRLActionPrediction:
    """RLinf model builder for ``model_type: ddvla``."""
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
    if getattr(config, "mask_token_id", None) is None:
        raise ValueError(f"expected mask_token_id in {cfg.model_path}/config.json or model.mask_token_id, found none")

    model = DDVLAForRLActionPrediction.from_pretrained(
        cfg.model_path,
        torch_dtype=torch_dtype,
        config=config,
        # Bidirectional attention exists only on the SDPA path of the OpenVLA-OFT transformers fork.
        attn_implementation="sdpa",
        action_dim=cfg.action_dim,
        num_action_chunks=cfg.num_action_chunks,
        add_value_head=cfg.add_value_head,
        max_prompt_length=cfg.max_prompt_length,
        num_denoise_steps=cfg.get("num_denoise_steps", 2),
        action_vocab_only=cfg.get("action_vocab_only", True),
        choice_temperature=cfg.get("choice_temperature", 1.0),
        unnorm_by_task=cfg.get("unnorm_by_task", False),
        use_proprio=cfg.get("use_proprio", True),
        proprio_dim=cfg.get("proprio_dim", 8),
        image_preprocess=cfg.get("image_preprocess", "rlinf"),
        action_input=cfg.get("action_input", "mask"),
        detach_critic_input=cfg.get("detach_critic_input", False),
    )
    attn = model.language_model.config._attn_implementation
    assert attn == "sdpa", f"expected sdpa attention for bidirectional decoding, found {attn!r}"
    model.vision_backbone.set_num_images_in_input(cfg.get("num_images_in_input", 2))

    if model.proprio_projector is not None:
        state = _load_component(cfg.model_path, cfg, "proprio_projector")
        if state is not None:
            model.proprio_projector.load_state_dict(state)
        elif cfg.get("allow_random_proprio_projector", False):
            logger.warning(f"No proprio_projector checkpoint in {cfg.model_path}; using a random initialization.")
        else:
            raise FileNotFoundError(
                f"expected a proprio_projector*checkpoint.pt in {cfg.model_path} or model.proprio_projector_path; "
                "set model.allow_random_proprio_projector=True only for untrained smoke tests"
            )

    model.to(torch_dtype)
    model_config, input_processor = get_model_config_and_input_processor(cfg)
    model.setup_config_and_processor(model_config, input_processor)
    return model
