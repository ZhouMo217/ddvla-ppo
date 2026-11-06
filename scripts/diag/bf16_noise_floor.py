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

Round 2 (same day): besides the path-level ratio (RLinf logprob_type chunk_level, 56 tokens summed), also report
the per-token ratio (token_level) and the per-chunk-step ratio (action_level, 7 tokens summed), plus clip fractions
at 0.2, and repeat the bf16 scan with the final norm + lm_head computed in fp32 ("head32") to see how much of the
floor comes from rounding the logits to bf16.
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


def token_logprob(model, forward_inputs):
    with torch.no_grad():
        out = model.default_forward(forward_inputs, compute_logprobs=True)
    return out["logprobs"].float().reshape(out["logprobs"].shape[0], -1)


def path_logprob(model, forward_inputs):
    return token_logprob(model, forward_inputs).sum(-1)


def granular_stats(d):
    """d: [B, 56] per-token log-ratio. Mean |r-1| and clip fraction (|r-1|>0.2) at token/action/chunk level."""
    levels = {"token": d, "action": d.reshape(d.shape[0], -1, 7).sum(-1), "chunk": d.sum(-1)}
    return {k: (float((v.exp() - 1).abs().mean()), float(((v.exp() - 1).abs() > 0.2).float().mean())) for k, v in levels.items()}


def install_fp32_head(model):
    """Final RMSNorm and lm_head in fp32 (weights from an fp32 copy that set_perturbed keeps in sync)."""
    import types

    import torch.nn.functional as F

    lm = model.language_model
    norm, head = lm.model.norm, lm.lm_head
    model._head32 = {"norm": norm.weight.detach().float().clone(), "head": head.weight.detach().float().clone()}

    def norm_fwd(self, x):
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return model._head32["norm"] * x

    def head_fwd(self, x):
        return F.linear(x.float(), model._head32["head"])

    norm.forward = types.MethodType(norm_fwd, norm)
    head.forward = types.MethodType(head_fwd, head)
    return {"norm": "language_model.model.norm.weight", "head": "language_model.lm_head.weight"}


@torch.no_grad()
def set_perturbed(model, master, eps, head32_names=None):
    for i, (name, p) in enumerate(model.named_parameters()):
        g = torch.Generator(device=p.device).manual_seed(1000 + i)
        sign = torch.randint(0, 2, p.shape, generator=g, device=p.device, dtype=torch.int8).float().mul_(2).sub_(1)
        new = master[name] + eps * sign
        p.copy_(new.to(p.dtype))
        if head32_names:
            for k, n in head32_names.items():
                if n == name:
                    model._head32[k].copy_(new)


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
    # NOISE_DTYPE=fp16 runs the "bf16" rows in fp16 instead (10 vs 7 mantissa bits, range 6.5e4).
    low = torch.float16 if os.environ.get("NOISE_DTYPE") == "fp16" else torch.bfloat16
    print(f"low-precision dtype: {low}")
    bf16 = build_ddvla(make_cfg(model_dir, "bf16"), low).cuda().eval()
    master = {n: p.detach().float().clone() for n, p in bf16.named_parameters()}
    _, result = bf16.predict_action_batch(env_obs=env_obs, do_sample=True, temperature=1.0, top_k=-1, top_p=1.0)
    fi = result["forward_inputs"]
    base_tok16 = token_logprob(bf16, fi)
    base_bf16 = base_tok16.sum(-1)
    print(f"non-finite token log-probs: {int((~torch.isfinite(base_tok16)).sum())}")
    prev = result["prev_logprobs"].float().reshape(batch, -1).sum(-1)
    print(f"bf16 recompute vs rollout: max |diff| {float((base_bf16 - prev).abs().max()):.3e}")

    fp32 = build_ddvla(make_cfg(model_dir, "fp32"), torch.float32).cuda().eval()
    fi32 = {k: (v.float() if torch.is_tensor(v) and v.dtype in (torch.bfloat16, torch.float16) else v) for k, v in fi.items()}
    base_tok32 = token_logprob(fp32, fi32)
    base_fp32 = base_tok32.sum(-1)
    print(f"fp32 vs bf16 path log-prob of the same tokens: mean |diff| {float((base_fp32 - base_bf16).abs().mean()):.3f}")

    eps_list = [0.0, 1e-9, 1e-7, 3e-7, 1e-6, 1e-5]
    ref32 = {}
    for eps in eps_list:
        set_perturbed(fp32, master, eps)
        ref32[eps] = token_logprob(fp32, fi32) - base_tok32
    hdr = f"{'eps':>8} | {'token |r-1| clip':>17} | {'action |r-1| clip':>18} | {'chunk |r-1| clip':>17}"

    def show(name, deltas):
        print(f"\n[{name}]  (|r-1| mean, fraction with |r-1|>0.2)")
        print(hdr)
        for eps in eps_list:
            st = granular_stats(deltas[eps])
            print(f"{eps:8.0e} | " + " | ".join(f"{st[k][0]:9.4f} {st[k][1]:6.1%}" for k in ("token", "action", "chunk")))

    show("fp32 forward = true change", ref32)
    d16 = {}
    for eps in eps_list:
        set_perturbed(bf16, master, eps)
        d16[eps] = token_logprob(bf16, fi) - base_tok16
    show("bf16 forward (current training)", d16)
    tok = d16[1e-9]
    print(f"bf16 eps=1e-9: per-token log-ratio std {float(tok.std()):.4f}, path std {float(tok.sum(-1).std()):.4f}, "
          f"sqrt(56)*token std {float(tok.std()) * 56 ** 0.5:.4f} (equal if tokens independent)")

    set_perturbed(bf16, master, 0.0)
    names = install_fp32_head(bf16)
    base_h = token_logprob(bf16, fi)
    print(f"\nhead32 vs fp32 path log-prob of the same tokens: mean |diff| {float((base_h.sum(-1) - base_fp32).abs().mean()):.3f}")
    dh = {}
    for eps in eps_list:
        set_perturbed(bf16, master, eps, names)
        dh[eps] = token_logprob(bf16, fi) - base_h
    show("bf16 body + fp32 final norm/lm_head", dh)

if __name__ == "__main__":
    main()
