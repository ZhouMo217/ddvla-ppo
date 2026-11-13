"""GR00T N1.5 flow-matching action head, sized for the OpenVLA backbone.

Vendored from starVLA v1.6 ``starVLA/model/modules/action_model/GR00T_ActionHeader.py`` (MIT),
which in turn is NVIDIA's GR00T N1.5 flow-matching head (Apache-2.0). The original embeds its
configuration in starVLA's ``framework.action_model`` tree and carries a ``get_action_model``
factory; here the config is a plain dataclass and the module is framework-free apart from
``cross_attention_dit``, so both the environment-A SFT trainer and RLinf can build it.

Layout (same as starVLA's LIBERO recipe): the VLM's last hidden states are the DiT
cross-attention conditioner; a learnable state encoder, 32 future tokens and the noised action
chunk form the DiT sequence; an MLP decodes a velocity per action position.

Time convention (GR00T): t goes from 0 (noise) to 1 (data), velocity points from noise to data,
and one Euler step is ``x += dt * v`` with ``dt = 1 / num_steps``.
"""

import dataclasses
from typing import Optional

import torch
from torch import nn
from torch.distributions import Beta

from openvla_flow.action_encoder import ActionEncoder
from openvla_flow.cross_attention_dit import DiT


@dataclasses.dataclass
class FlowHeadConfig:
    """Shape of the action head; values follow starVLA's LIBERO training recipe."""

    # VLM last-hidden width (OpenVLA / Llama-2-7B); the DiT cross-attention key/value width.
    input_dim: int = 4096
    action_dim: int = 7
    action_horizon: int = 8
    state_dim: int = 8
    hidden_size: int = 1024  # MLP width of the state encoder / action decoder
    num_layers: int = 16
    num_attention_heads: int = 12
    attention_head_dim: int = 64  # DiT-B: 12 * 64 = 768 action-token width
    dropout: float = 0.2
    num_target_vision_tokens: int = 32
    num_inference_timesteps: int = 4
    num_timestep_buckets: int = 1000
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    max_seq_len: int = 1024
    add_pos_embed: bool = True

    @property
    def token_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim


class MLP(nn.Module):
    """Two-layer ReLU MLP (starVLA's ``MLP``)."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(torch.relu(self.layer1(x)))


class FlowActionHead(nn.Module):
    """Flow-matching action head: DiT over (state, future tokens, noised actions), conditioned on VLM hidden states."""

    def __init__(self, config: Optional[FlowHeadConfig] = None, **overrides):
        super().__init__()
        self.config = config or FlowHeadConfig(**overrides)
        if overrides and config is not None:
            raise ValueError("pass either a FlowHeadConfig or keyword overrides, not both")
        cfg = self.config

        self.action_horizon = cfg.action_horizon
        self.action_dim = cfg.action_dim
        self.num_inference_timesteps = cfg.num_inference_timesteps
        self.num_timestep_buckets = cfg.num_timestep_buckets
        self.token_dim = cfg.token_dim
        self.hidden_size = cfg.hidden_size

        self.model = DiT(
            num_attention_heads=cfg.num_attention_heads,
            attention_head_dim=cfg.attention_head_dim,
            output_dim=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            final_dropout=True,
            norm_type="ada_norm",
            interleave_self_attention=True,
            positional_embeddings=None,
            cross_attention_dim=cfg.input_dim,
        )

        self.state_encoder = (
            MLP(input_dim=cfg.state_dim, hidden_dim=cfg.hidden_size, output_dim=cfg.token_dim) if cfg.state_dim else None
        )
        self.action_encoder = ActionEncoder(action_dim=cfg.action_dim, hidden_size=cfg.token_dim)
        self.action_decoder = MLP(input_dim=cfg.hidden_size, hidden_dim=cfg.hidden_size, output_dim=cfg.action_dim)

        self.future_tokens = nn.Embedding(cfg.num_target_vision_tokens, cfg.token_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)
        if cfg.add_pos_embed:
            self.position_embedding = nn.Embedding(cfg.max_seq_len, cfg.token_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(cfg.noise_beta_alpha, cfg.noise_beta_beta)

    # ------------------------------------------------------------------ shared pieces

    def encode_state(self, state: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """``[B, state_dim]`` or ``[B, 1, state_dim]`` proprio to ``[B, 1, token_dim]``.

        The batch comes from the data pipeline in float32 while the head may be bf16, so the dtype
        is aligned here rather than at every call site.
        """
        if self.state_encoder is None:
            return None
        if state is None:
            raise ValueError("this head was built with state_dim > 0 but received no state")
        param = next(self.state_encoder.parameters())
        state = state.to(device=param.device, dtype=param.dtype)
        if state.dim() == 2:
            state = state.unsqueeze(1)
        return self.state_encoder(state)

    def sample_time(self, batch_size: int, device, dtype) -> torch.Tensor:
        """SFT noise level: Beta(1.5, 1.0) clipped to [0, noise_s], then mirrored to [0, 1] (t=0 is noise)."""
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype).clamp(max=self.config.noise_s)
        return (self.config.noise_s - sample) / self.config.noise_s

    def _timestep_buckets(self, idx: torch.Tensor) -> torch.Tensor:
        return (idx.float() / self.num_inference_timesteps * self.num_timestep_buckets).long()

    def _dit_action_hidden(
        self,
        vl_embs: torch.Tensor,
        x_t: torch.Tensor,
        timestep_buckets: torch.Tensor,
        state_features: Optional[torch.Tensor],
        encoder_attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run the DiT and return its hidden state at the action positions, ``[B, horizon, hidden_size]``."""
        action_features = self.action_encoder(x_t, timestep_buckets)
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], device=x_t.device)
            action_features = action_features + self.position_embedding(pos_ids).unsqueeze(0)
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(x_t.shape[0], -1, -1)
        sequence = (
            torch.cat((state_features, future_tokens, action_features), dim=1)
            if state_features is not None
            else torch.cat((future_tokens, action_features), dim=1)
        )
        model_output = self.model(
            hidden_states=sequence,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=timestep_buckets,
        )
        return model_output[:, -self.action_horizon :]

    # ------------------------------------------------------------------ inference

    def predict_action(
        self,
        vl_embs: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Deterministic Euler integration from noise to actions, ``[B, horizon, action_dim]``."""
        num_steps = num_steps or self.num_inference_timesteps
        state_features = self.encode_state(state)
        actions = torch.randn(
            (vl_embs.shape[0], self.action_horizon, self.action_dim),
            dtype=vl_embs.dtype,
            device=vl_embs.device,
            generator=generator,
        )
        for idx in range(num_steps):
            buckets = self._timestep_buckets(torch.full((vl_embs.shape[0],), idx, device=vl_embs.device))
            hidden = self._dit_action_hidden(vl_embs, actions, buckets, state_features, encoder_attention_mask)
            actions = actions + (1.0 / num_steps) * self.action_decoder(hidden)
        return actions

    def denoise_step(
        self,
        vl_embs: torch.Tensor,
        x_t: torch.Tensor,
        idx: torch.Tensor,
        state_features: Optional[torch.Tensor],
        encoder_attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One Euler step for a per-sample denoise index.

        Returns ``(mean, hidden)``: the deterministic next state ``x_t + dt * v`` and the DiT hidden
        state at the action positions. The RL policy turns ``mean`` and ``hidden`` into a Gaussian
        (ReinFlow), so mean and log-prob use exactly the same network evaluation.
        """
        idx = idx.to(vl_embs.device)
        param = next(self.parameters())
        x_t = x_t.to(device=param.device, dtype=param.dtype)
        buckets = self._timestep_buckets(idx)
        hidden = self._dit_action_hidden(vl_embs, x_t, buckets, state_features, encoder_attention_mask)
        dt = (1.0 / self.num_inference_timesteps) * torch.ones_like(x_t[:, :1, :])
        return x_t + dt * self.action_decoder(hidden), hidden

    # ------------------------------------------------------------------ training

    def flow_loss(
        self,
        vl_embs: torch.Tensor,
        actions: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        repeated_diffusion_steps: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flow-matching MSE against the ground-truth velocity, ``(loss, mse_unreduced_mean)``.

        ``vl_embs``/``actions`` may be repeated along the batch dimension to draw several noise
        samples per example (starVLA's ``repeated_diffusion_steps``).
        """
        param = next(self.parameters())
        actions = actions.to(device=param.device, dtype=param.dtype)
        noise = torch.randn_like(actions)
        t = self.sample_time(actions.shape[0], actions.device, actions.dtype)
        t = t[:, None, None]
        x_t = (1.0 - t) * noise + t * actions
        target_velocity = actions - noise

        state_features = self.encode_state(state)
        buckets = (t[:, 0, 0] * self.num_timestep_buckets).long()
        hidden = self._dit_action_hidden(vl_embs, x_t, buckets, state_features, encoder_attention_mask)
        predicted_velocity = self.action_decoder(hidden)
        # Loss arithmetic in fp32 (the reference keeps the PPO-side numerics in fp32); the head's
        # forward may still run in bf16 under autocast.
        loss = nn.functional.mse_loss(
            predicted_velocity.float(), target_velocity.float(), reduction="mean"
        )
        return loss, loss.detach()


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
