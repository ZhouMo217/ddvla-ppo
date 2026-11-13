"""RLinf policy for OpenVLA + GR00T flow-matching head with ReinFlow exploration.

The observation path is DDVLA's (same 2-camera prompt, proprio projector, left padding and
position numbering); only action generation differs: a GR00T DiT head integrates a 4-step Euler
flow from noise instead of decoding masked action tokens.

Exploration and log-probs follow RLinf's GR00T ``noise_method: reinflow``
(``rlinf/models/embodiment/gr00t/gr00t_n1d5/gr00t_action_model.py``): one denoise step per sample is
chosen uniformly, that step's Euler mean gets Gaussian noise whose per-position std comes from a
state-conditioned ``ExploreNoiseNet`` over the DiT's action hidden states, and the log-prob of that
step is the decision's log-prob. All other steps are deterministic. One decision = one 8-step
chunk, so ``logprob_type: chunk_level`` sums the 8 x 7 Gaussians.
"""

import math
from typing import Any, Optional

import numpy as np
import torch

from rlinf.models.embodiment.modules.explore_noise_net import ExploreNoiseNet
from rlinf.models.embodiment.openvla_oft.rlinf.openvla_oft_action_model import (
    OpenVLAOFTForRLActionPrediction,
)
from rlinf.utils.logging import get_logger

from ddvla_ppo.policy import DDVLAForRLActionPrediction, to_libero_gripper
from openvla_flow.head import FlowActionHead, FlowHeadConfig

logger = get_logger()


class OpenVLAFlowForRLActionPrediction(DDVLAForRLActionPrediction):
    """ReinFlow PPO policy over a flow-matching action head.

    Extra arguments over the DDVLA policy: ``num_denoise_steps`` counts Euler steps (not DDVLA's
    mask rounds), and ``noise_method`` selects the exploration distribution (``reinflow`` or
    ``none``, the latter for deterministic evaluation-only models).
    """

    def __init__(
        self,
        config,
        action_dim: int,
        num_action_chunks: int,
        add_value_head: bool,
        max_prompt_length: int,
        num_denoise_steps: int = 4,
        use_proprio: bool = True,
        proprio_dim: int = 8,
        image_preprocess: str = "rlinf",
        unnorm_by_task: bool = False,
        detach_critic_input: bool = False,
        noise_method: str = "flow_noise",
        noise_logvar_range: tuple[float, float] = (0.08, 0.16),
        noise_hidden_dims: tuple[int, ...] = (128, 64),
        head_hidden_size: int = 1024,
        head_num_layers: int = 16,
        head_dropout: float = 0.2,
        head_num_target_vision_tokens: int = 32,
        head_state_dim: Optional[int] = None,
        logprob_scale: float = 1.0,
        joint_logprob: bool = False,
    ) -> None:
        super().__init__(
            config,
            action_dim,
            num_action_chunks,
            add_value_head,
            max_prompt_length,
            num_denoise_steps=1,  # DDVLA's mask rounds; unused here
            action_vocab_only=True,
            choice_temperature=1.0,
            use_proprio=use_proprio,
            proprio_dim=proprio_dim,
            image_preprocess=image_preprocess,
            action_input="zeros",  # zero action slots, as in the flow SFT
            unnorm_by_task=unnorm_by_task,
            detach_critic_input=detach_critic_input,
        )
        self.denoise_steps = int(num_denoise_steps)
        # RLinf's openpi calls it ``flow_noise``; GR00T calls the same state-conditioned noise net
        # ``reinflow``. Both are accepted.
        self.noise_method = "flow_noise" if noise_method == "reinflow" else noise_method
        if self.noise_method not in ("flow_noise", "none"):
            raise ValueError(f"expected noise_method 'flow_noise' or 'none', found {noise_method!r}")
        # joint_logprob=True: every denoise step injects noise and the decision log-prob is the
        # mean over the initial-noise term and the per-step terms (RLinf openpi's convention).
        self.joint_logprob = bool(joint_logprob)
        # One decision's log-prob is a sum of 8 x 7 per-element Gaussians, and PPO's ratio
        # exponentiates it. 1.0 matches the references; < 1 tempers it if the lr smoke says so.
        self.logprob_scale = float(logprob_scale)

        state_dim = head_state_dim if head_state_dim is not None else (proprio_dim if use_proprio else 0)
        self.flow_head = FlowActionHead(
            FlowHeadConfig(
                input_dim=self.llm_dim,
                action_dim=action_dim,
                action_horizon=num_action_chunks,
                state_dim=state_dim,
                hidden_size=head_hidden_size,
                num_layers=head_num_layers,
                dropout=head_dropout,
                num_target_vision_tokens=head_num_target_vision_tokens,
                num_inference_timesteps=self.denoise_steps,
            )
        )
        self.flow_head.to(torch.float32)
        if self.noise_method == "flow_noise":
            self.reinflow_noise_net = ExploreNoiseNet(
                in_dim=head_hidden_size,
                out_dim=action_dim,
                hidden_dims=list(noise_hidden_dims),
                activation_type="tanh",
                noise_logvar_range=list(noise_logvar_range),
                noise_scheduler_type="learn",
            )
            self.reinflow_noise_net.to(torch.float32)

    def setup_config_and_processor(self, model_config, input_processor) -> None:
        # DDVLA's version also builds its discrete decode config, which needs mask_token_id.
        OpenVLAOFTForRLActionPrediction.setup_config_and_processor(self, model_config, input_processor)

    def freeze_vlm(self) -> int:
        """Freeze the VLM prefix encoder, as openpi's ``train_expert_only`` does for its expert.

        The flow head (the "expert"), the noise net and the value head keep training. Call after
        the weights are loaded so ``requires_grad`` reflects the loaded model.
        """
        frozen = 0
        for module in (self.vision_backbone, self.language_model, self.proprio_projector):
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad = False
                frozen += 1
        return frozen

    # ------------------------------------------------------------------ shared pieces

    def _encode_prefix(self, input_ids, attention_mask, pixel_values, proprio=None):
        """Encode the observation like the SFT forward: prefix hidden states, mask and proprio.

        The LLM sees ``[BOS, patches(+proprio), prompt, 56 zero action slots, STOP]`` exactly as in
        training; only the prefix positions (everything before the action slots) are returned, so
        the DiT conditions on observation-only hidden states.
        """
        ctx = self._encode_context(input_ids, attention_mask, pixel_values, proprio)
        zeros = torch.zeros(
            ctx.prefix_embeddings.shape[0],
            self.action_length,
            ctx.prefix_embeddings.shape[2],
            dtype=ctx.prefix_embeddings.dtype,
            device=ctx.prefix_embeddings.device,
        )
        embeddings = torch.cat([ctx.prefix_embeddings, zeros, ctx.stop_embeddings], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=embeddings.is_cuda):
            out = self.language_model(
                input_ids=None,
                attention_mask=ctx.attention_mask,
                position_ids=ctx.position_ids,
                past_key_values=None,
                inputs_embeds=embeddings,
                labels=None,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
        hidden = out.hidden_states[-1][:, : ctx.action_start]
        mask = ctx.attention_mask[:, : ctx.action_start].bool()
        return hidden, mask, proprio

    def _state_features(self, proprio, dtype):
        if self.flow_head.state_encoder is None:
            return None
        if proprio is None:
            raise ValueError("this policy was built with a state encoder but received no proprio")
        return self.flow_head.encode_state(proprio.to(dtype))

    def _prefix_values(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Value of the observation: masked mean over prefix hidden states, in float32."""
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self._values(pooled).float()

    @staticmethod
    def get_logprob_norm(sample: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Elementwise Gaussian log-prob; zero where ``sigma == 0`` (deterministic steps)."""
        zero = sigma == 0
        sigma_safe = torch.where(zero, torch.ones_like(sigma), sigma)
        log_prob = (
            -torch.log(sigma_safe)
            - 0.5 * math.log(2.0 * math.pi)
            - 0.5 * ((sample - mu) / sigma_safe) ** 2
        )
        return torch.where(zero, torch.zeros_like(log_prob), log_prob)

    def _to_env_actions(self, normalized: torch.Tensor, task_descriptions) -> torch.Tensor:
        """Normalized chunk ``[B, H, action_dim]`` to LIBERO actions (per-suite q99 unnorm + gripper)."""
        chunk = normalized.detach().float().cpu().numpy()
        actions = np.empty_like(chunk)
        for key, idx in self._group_by_unnorm_key(task_descriptions):
            actions[idx] = self._unnormalize_actions(
                chunk[idx].reshape(-1, self.action_dim), key
            ).reshape(len(idx), -1, self.action_dim)
        actions = to_libero_gripper(actions)
        return torch.as_tensor(actions, dtype=torch.float32)

    # ----------------------------------------------------------------- rollout

    def _has_noise_net(self) -> bool:
        return getattr(self, "reinflow_noise_net", None) is not None

    def _flat_logprob(self, sample: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self.get_logprob_norm(sample, mu, sigma).reshape(sample.shape[0], -1)

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        calculate_logprobs: bool = True,
        calculate_values: bool = True,
        do_sample: bool = True,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Sample one action chunk per observation and record the flow chain.

        Mirrors RLinf's openpi RL sampler: with ``joint_logprob`` every denoise step injects
        ``flow_noise`` and the decision log-prob is the mean over the (initial noise + step) terms;
        otherwise one step per sample carries a Gaussian and the rest are deterministic. The flow
        arithmetic is float32 even though the network forward runs in bf16.
        """
        inputs = self._prepare_inputs(env_obs)
        hidden, mask, proprio = self._encode_prefix(**inputs)
        state_features = self._state_features(proprio, hidden.dtype) if proprio is not None else None
        batch = hidden.shape[0]
        device = hidden.device
        steps = self.denoise_steps

        explore = bool(do_sample) and self._has_noise_net()
        if explore and self.joint_logprob:
            denoise_inds = torch.arange(steps, device=device)[None].expand(batch, -1).contiguous()
        elif explore:
            chosen = torch.randint(0, steps, (batch,), device=device)
            denoise_inds = chosen[:, None].expand(batch, steps).contiguous()
        else:
            denoise_inds = torch.zeros(batch, steps, dtype=torch.long, device=device)

        x = torch.randn(batch, self.num_action_chunks, self.action_dim, device=device, dtype=torch.float32)
        chains = [x]
        logprob = torch.zeros(batch, self.action_length, device=device, dtype=torch.float32)
        if explore and self.joint_logprob:
            # The initial noise is part of the path: log N(x_0; 0, I).
            logprob = logprob + self._flat_logprob(x, torch.zeros_like(x), torch.ones_like(x))

        for step in range(steps):
            active = denoise_inds[:, step] == step
            step_idx = torch.full((batch,), step, dtype=torch.long, device=device)
            mean, action_hidden = self.flow_head.denoise_step(
                hidden, x, step_idx, state_features, mask
            )
            mean = mean.float()
            if explore and bool(active.any()):
                std = self.reinflow_noise_net(action_hidden).float()
                x = mean + std * torch.randn_like(mean)
                step_logprob = self._flat_logprob(x, mean, std)
                logprob = torch.where(active[:, None], logprob + step_logprob, logprob)
            else:
                x = mean
            chains.append(x)

        if self.joint_logprob:
            logprob = logprob / float(steps + 1)
        logprob = logprob * self.logprob_scale

        if hasattr(self, "value_head") and calculate_values:
            values = self._prefix_values(hidden, mask)
        else:
            values = torch.zeros(batch, 1, dtype=torch.float32, device=device)

        forward_inputs = dict(inputs)
        forward_inputs.update(
            chains=torch.stack(chains, dim=1),
            denoise_inds=denoise_inds,
        )
        return (
            self._to_env_actions(x, env_obs["task_descriptions"]),
            {"prev_logprobs": logprob, "prev_values": values, "forward_inputs": forward_inputs},
        )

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
        hidden, mask, proprio = self._encode_prefix(
            forward_inputs["input_ids"],
            forward_inputs["attention_mask"],
            forward_inputs["pixel_values"],
            forward_inputs.get("proprio"),
        )
        batch = hidden.shape[0]
        device = hidden.device
        rows = torch.arange(batch, device=device)
        denoise_inds = forward_inputs["denoise_inds"].to(device)
        chains = forward_inputs["chains"]

        logprobs = None
        if compute_logprobs or compute_entropy:
            state_features = self._state_features(proprio, hidden.dtype) if proprio is not None else None
            if self.joint_logprob:
                logprobs = self._flat_logprob(
                    chains[:, 0].float(), torch.zeros_like(chains[:, 0]).float(), torch.ones_like(chains[:, 0]).float()
                )
                for step in range(self.denoise_steps):
                    active = denoise_inds[:, step] == step
                    step_idx = torch.full((batch,), step, dtype=torch.long, device=device)
                    mean, action_hidden = self.flow_head.denoise_step(
                        hidden, chains[:, step], step_idx, state_features, mask
                    )
                    std = self.reinflow_noise_net(action_hidden).float()
                    step_logprob = self._flat_logprob(chains[:, step + 1].float(), mean.float(), std)
                    logprobs = torch.where(active[:, None], logprobs + step_logprob, logprobs)
                logprobs = logprobs / float(self.denoise_steps + 1)
            else:
                chosen = denoise_inds[:, 0]
                mean, action_hidden = self.flow_head.denoise_step(
                    hidden, chains[rows, chosen], chosen, state_features, mask
                )
                std = self.reinflow_noise_net(action_hidden).float()
                logprobs = self._flat_logprob(chains[rows, chosen + 1].float(), mean.float(), std)
            logprobs = logprobs * self.logprob_scale

        values = self._prefix_values(hidden, mask) if compute_values else None
        return {"logprobs": logprobs, "entropy": None, "values": values}
