"""Smoke: load an ``openvla_flow`` SFT checkpoint through the RLinf builder and run one rollout.

Checks the checkpoint contract between the environment-A SFT and the RLinf policy: the merged
weights, ``proprio_projector--*.pt`` and ``action_head--*.pt`` all load, and
``predict_action_batch`` / ``default_forward`` produce finite actions, log-probs and values.

    CUDA_VISIBLE_DEVICES=4 RLinf/.venv/bin/python scripts/smoke/flow_checkpoint_smoke.py <ckpt_dir>

Runs in environment B. Needs a free GPU (a 7B bf16 model plus activations).
"""

import argparse
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from openvla_flow.build import build_openvla_flow

REPO = Path(__file__).resolve().parents[2]
INSTRUCTION = "pick up the black bowl between the plate and the ramekin and place it on the plate"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()

    # Hydra composes `model/openvla_oft@actor.model` with the config's override block; mirror that here
    # (the raw YAML alone lacks the OFT defaults the builder reads, e.g. hidden_size).
    model_cfg = OmegaConf.merge(
        OmegaConf.load(REPO / "RLinf/examples/embodiment/config/model/openvla_oft.yaml"),
        OmegaConf.load(REPO / "configs/libero_spatial_ppo_openvla_flow.yaml").actor.model,
    )
    model_cfg.model_type = "openvla_flow"
    model_cfg.model_path = str(checkpoint)
    model_cfg.precision = "bf16"

    model = build_openvla_flow(model_cfg, torch_dtype=torch.bfloat16)
    print(f"built {type(model).__name__} from {checkpoint}")

    saved_path = next(checkpoint.glob("action_head*checkpoint.pt"))
    saved = torch.load(saved_path, map_location="cpu", weights_only=True)
    first_key = next(iter(saved))
    loaded = model.flow_head.state_dict()[first_key.removeprefix("module.")]
    assert torch.equal(loaded.cpu(), saved[first_key]), f"action head weight mismatch on {first_key}"
    print(f"action head matches {saved_path.name} ({len(saved)} tensors)")

    model = model.to(args.device).eval()
    batch = 2
    obs = {
        "main_images": torch.randint(0, 255, (batch, 224, 224, 3), dtype=torch.uint8),
        "wrist_images": torch.randint(0, 255, (batch, 224, 224, 3), dtype=torch.uint8),
        "states": torch.randn(batch, 8),
        "task_descriptions": [INSTRUCTION] * batch,
    }

    with torch.no_grad():
        actions, result = model.predict_action_batch(obs, do_sample=False)
    print("deterministic rollout: actions", tuple(actions.shape), actions.dtype)
    assert torch.isfinite(actions).all(), "non-finite actions"
    assert actions.shape == (batch, model.num_action_chunks, model.action_dim)
    assert actions[..., -1].abs().eq(1).all(), "gripper should be +/-1 after the LIBERO transform"

    with torch.no_grad():
        _, sampled = model.predict_action_batch(obs, do_sample=True)
        forward = model.default_forward(sampled["forward_inputs"], compute_logprobs=True, compute_values=True)
    logprob = sampled["prev_logprobs"]
    assert torch.isfinite(logprob).all() and torch.isfinite(forward["values"]).all()
    assert logprob.shape == (batch, model.action_length)
    assert forward["logprobs"].shape == logprob.shape
    # bf16 recomputation is not bitwise identical (the CPU test checks fp32); report the gap.
    gap = (forward["logprobs"] - logprob).abs().max().item()
    print(f"sampled rollout: logprob {tuple(logprob.shape)} sum {logprob.sum(dim=1).tolist()}")
    print(f"values {tuple(sampled['prev_values'].shape)}, chains {tuple(sampled['forward_inputs']['chains'].shape)}")
    print(f"recompute |dlogprob|max = {gap:.4f} (bf16; fp32 identity is covered by tests/test_flow_policy.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
