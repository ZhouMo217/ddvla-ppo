"""Is PPO's |ratio-1| after one small update a real policy change or bf16 noise? (2026-11-06)

Observation: at lr 3.3e-7 .. 1.25e-6 the mean |ratio-1| after ONE update stayed flat (~0.105 from E0 5k, ~0.36 from
E0 50k) instead of scaling with lr. Hypothesis: any change to the fp32 master weights changes how bf16 rounding
accumulates in the forward pass, so the 56-token path log-prob moves by a noise floor that does not depend on the
update size.

Test on one GPU, same arithmetic as training (fp32 master weights, bf16 compute): sample action paths with the bf16
model, then add eps * random_sign to every fp32 master weight, cast back to bf16, and recompute the path log-probs of
the same tokens. Do the same in a pure fp32 model for the "true" change. If the bf16 change is flat in eps while the
fp32 change scales with eps, the floor is numerical.

    CUDA_VISIBLE_DEVICES=2 RLinf/.venv/bin/python scripts/diag/bf16_noise_floor.py <model_dir> [batch]
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "RLinf")]
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(sys.prefix, ".libero"))

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from ddvla_ppo.policy import build_ddvla  # noqa: E402


def make_cfg(model_path: str, precision: str):
    return OmegaConf.create(
        {
            "model_type": "ddvla", "model_path": model_path, "precision": precision,
            "action_dim": 7, "num_action_chunks": 8, "add_value_head": False, "max_prompt_length": 128,
            "center_crop": False, "unnorm_key": "libero_spatial_no_noops", "num_images_in_input": 2,
            "trust_remote_code": True, "mask_token_id": 32001, "num_denoise_steps": 2, "use_proprio": True,
            "action_vocab_only": True, "image_preprocess": "rlinf", "hidden_size": 4096, "vocab_size": 32000,
            "image_size": [224, 224], "is_lora": False, "low_cpu_mem_usage": True,
        }
    )


def path_logprob(model, forward_inputs):
    with torch.no_grad():
        out = model.default_forward(forward_inputs, compute_logprobs=True)
    return out["logprobs"].float().reshape(out["logprobs"].shape[0], -1).sum(-1)


@torch.no_grad()
def set_perturbed(model, master, eps):
    for i, (name, p) in enumerate(model.named_parameters()):
        g = torch.Generator(device=p.device).manual_seed(1000 + i)
        sign = torch.randint(0, 2, p.shape, generator=g, device=p.device, dtype=torch.int8).float().mul_(2).sub_(1)
        p.copy_((master[name] + eps * sign).to(p.dtype))


def main():
    model_dir = sys.argv[1]
    batch = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    ref = torch.load(os.path.join(ROOT, "runs", "ab_parity", "ref.pt"), map_location="cpu", weights_only=False)
    env_obs = {
        "main_images": torch.as_tensor(ref["main_image"]).unsqueeze(0).repeat(batch, 1, 1, 1),
        "wrist_images": torch.as_tensor(ref["wrist_image"]).unsqueeze(0).repeat(batch, 1, 1, 1),
        "states": torch.as_tensor(ref["state"], dtype=torch.float32).unsqueeze(0).repeat(batch, 1),
        "task_descriptions": [ref["task"]] * batch,
    }
    torch.manual_seed(0)
    bf16 = build_ddvla(make_cfg(model_dir, "bf16"), torch.bfloat16).cuda().eval()
    master = {n: p.detach().float().clone() for n, p in bf16.named_parameters()}
    _, result = bf16.predict_action_batch(env_obs=env_obs, do_sample=True, temperature=1.0, top_k=-1, top_p=1.0)
    fi = result["forward_inputs"]
    base_bf16 = path_logprob(bf16, fi)
    prev = result["prev_logprobs"].float().reshape(batch, -1).sum(-1)
    print(f"bf16 recompute vs rollout: max |diff| {float((base_bf16 - prev).abs().max()):.3e}")

    fp32 = build_ddvla(make_cfg(model_dir, "fp32"), torch.float32).cuda().eval()
    fi32 = {k: (v.float() if torch.is_tensor(v) and v.dtype == torch.bfloat16 else v) for k, v in fi.items()}
    base_fp32 = path_logprob(fp32, fi32)
    print(f"fp32 vs bf16 path log-prob of the same tokens: mean |diff| {float((base_fp32 - base_bf16).abs().mean()):.3f}")

    print(f"{'eps':>8} | {'bf16 mean|r-1|':>15} {'bf16 std d':>11} | {'fp32 mean|r-1|':>15} {'fp32 std d':>11} | bf16 elems changed")
    for eps in [0.0, 1e-9, 1e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5]:
        set_perturbed(bf16, master, eps)
        d16 = path_logprob(bf16, fi) - base_bf16
        changed = sum(int((p.float() != master[n]).sum()) for n, p in bf16.named_parameters())
        total = sum(p.numel() for p in bf16.parameters())
        set_perturbed(fp32, master, eps)
        d32 = path_logprob(fp32, fi32) - base_fp32
        print(
            f"{eps:8.0e} | {float((d16.exp() - 1).abs().mean()):15.4f} {float(d16.std()):11.4f} | "
            f"{float((d32.exp() - 1).abs().mean()):15.4f} {float(d32.std()):11.4f} | {changed / total:.2%}"
        )


if __name__ == "__main__":
    main()
