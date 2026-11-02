"""A/B parity, part B (environment B): compare the RLinf ``ddvla`` policy against DDVLA's reference.

Reads ``runs/ab_parity/ref.pt`` from ``ab_parity_dump.py`` and builds the policy through the same
``build_ddvla`` RLinf would call, on a model directory that symlinks the openvla-7b weights and adds
the Spatial dataset statistics and the dumped proprio projector. fp32 throughout.

Checks:
1. identical inputs (DDVLA's pixel_values, unpadded prompt, proprio): our sequence assembly gives the
   same action logits as DDVLA for an all-mask and a partially fixed action input;
2. the same prompt left-padded to ``max_prompt_length`` as RLinf does, with position ids from the
   attention mask: logits unchanged;
3. the policy's own preprocessing from the raw observation (RLinf processor plus
   ``image_preprocess`` = ddvla) vs DDVLA's: pixel_values, proprio, and the resulting logits;
4. end to end: ``predict_action_batch`` on a batch of 2, then ``default_forward`` on its
   ``forward_inputs`` reproduces ``prev_logprobs`` and ``prev_values``.

Run from the repo root:
    CUDA_VISIBLE_DEVICES=0 RLinf/.venv/bin/python scripts/smoke/ab_parity_compare.py
"""

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "RLinf")]
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(sys.prefix, ".libero"))

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from ddvla_ppo.policy import build_ddvla  # noqa: E402

PARITY = os.path.join(ROOT, "runs", "ab_parity")
BASE = os.path.join(ROOT, "models", "openvla-7b")
STATS = os.path.join(ROOT, "models", "Openvla-oft-SFT-libero-spatial-traj1", "dataset_statistics.json")


def make_model_dir() -> str:
    model_dir = os.path.join(PARITY, "model")
    os.makedirs(model_dir, exist_ok=True)
    for name in os.listdir(BASE):
        link = os.path.join(model_dir, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join(BASE, name), link)
    for src in (STATS, os.path.join(PARITY, "proprio_projector--0_checkpoint.pt")):
        link = os.path.join(model_dir, os.path.basename(src))
        if not os.path.lexists(link):
            os.symlink(src, link)
    return model_dir


def compare(name, ours, ref, report):
    ours, ref = ours.float().cpu(), ref.float().cpu()
    report[name] = {
        "max_abs_diff": (ours - ref).abs().max().item(),
        "argmax_agree": (ours.argmax(-1) == ref.argmax(-1)).float().mean().item(),
    }


def main():
    ref = torch.load(os.path.join(PARITY, "ref.pt"), weights_only=False)
    cfg = OmegaConf.create(
        {
            "model_type": "ddvla",
            "model_path": make_model_dir(),
            "precision": "fp32",
            "action_dim": 7,
            "num_action_chunks": 8,
            "add_value_head": True,
            "value_type": "chunk_level",
            "max_prompt_length": 128,
            "center_crop": True,
            "unnorm_key": "libero_spatial_no_noops",
            "num_images_in_input": 2,
            "trust_remote_code": True,
            "mask_token_id": ref["mask_token_id"],
            "num_denoise_steps": 2,
            "use_proprio": True,
            # DDVLA's reference was produced with its own image transform; compare like with like.
            "image_preprocess": "ddvla",
            # Fields RLinf's OFT policy reads from the model config (as in its model/openvla_oft.yaml).
            "hidden_size": 4096,
            "vocab_size": 32000,
            "image_size": [224, 224],
            "is_lora": False,
            "low_cpu_mem_usage": True,
        }
    )
    model = build_ddvla(cfg, torch.float32).cuda().eval()
    report = {}
    L = model.action_length

    with torch.no_grad():
        # 1. identical inputs, no padding
        ids = ref["input_ids"].cuda()
        pv = ref["pixel_values"].cuda()
        proprio = ref["proprio"].reshape(1, -1).cuda()
        ctx = model._encode_context(ids, torch.ones_like(ids, dtype=torch.bool), pv, proprio)
        fn = model._logits_fn(ctx)
        for key in ("mask", "step1"):
            logits, _ = fn(ref[f"x_{key}"].cuda())
            compare(f"1_same_inputs_{key}", logits[..., : model.vocab_size], ref[f"logits_{key}"], report)

        # 2. RLinf-style left padding of the same prompt
        task = ref["task"]
        prompt = f"In: What action should the robot take to {task.lower()}?\nOut: "
        text = model.input_processor.tokenizer(prompt, padding="max_length", max_length=cfg.max_prompt_length, return_tensors="pt")
        padded_ids, padded_mask = text["input_ids"], text["attention_mask"]
        first = torch.argmax(padded_mask, dim=1, keepdim=True)
        padded_ids.scatter_(1, first, model.input_processor.tokenizer.pad_token_id)
        padded_mask.scatter_(1, first, 0)
        padded_ids[:, 0], padded_mask[:, 0] = 1, 1
        report["2_prompt_tokens_match"] = bool(torch.equal(padded_ids[padded_mask.bool()].unsqueeze(0), ref["input_ids"]))
        ctx = model._encode_context(padded_ids.cuda(), padded_mask.bool().cuda(), pv, proprio)
        fn = model._logits_fn(ctx)
        for key in ("mask", "step1"):
            logits, _ = fn(ref[f"x_{key}"].cuda())
            compare(f"2_left_padded_{key}", logits[..., : model.vocab_size], ref[f"logits_{key}"], report)

        # 3. preprocessing from the raw observation
        env_obs = {
            "main_images": torch.as_tensor(ref["main_image"]).unsqueeze(0),
            "wrist_images": torch.as_tensor(ref["wrist_image"]).unsqueeze(0),
            "states": torch.as_tensor(ref["state"], dtype=torch.float32).unsqueeze(0),
            "task_descriptions": [task],
        }
        prepared = model._prepare_inputs(env_obs)
        diff = (prepared["pixel_values"].float().cpu() - ref["pixel_values"]).abs()
        report["3_pixel_values"] = {"max_abs_diff": diff.max().item(), "mean_abs_diff": diff.mean().item()}
        report["3_proprio_max_abs_diff"] = (prepared["proprio"].cpu() - ref["proprio"].reshape(1, -1)).abs().max().item()
        ctx = model._encode_context(**prepared)
        logits, _ = model._logits_fn(ctx)(ref["x_mask"].cuda())
        compare("3_policy_preprocessing_mask", logits[..., : model.vocab_size], ref["logits_mask"], report)

        # 4. end to end on a batch of 2
        batch_obs = {
            "main_images": env_obs["main_images"].repeat(2, 1, 1, 1),
            "wrist_images": env_obs["wrist_images"].repeat(2, 1, 1, 1),
            "states": env_obs["states"].repeat(2, 1),
            "task_descriptions": [task, task],
        }
        torch.manual_seed(0)
        actions, result = model.predict_action_batch(env_obs=batch_obs, do_sample=True, temperature=1.0, top_k=-1, top_p=1.0)
        out = model.default_forward(
            forward_inputs=result["forward_inputs"], compute_logprobs=True, compute_entropy=True, compute_values=True
        )
        report["4_end_to_end"] = {
            "actions_shape": list(actions.shape),
            "gripper_values": sorted(set(actions[..., -1].flatten().tolist())),
            "logprob_bitwise_equal": bool(torch.equal(out["logprobs"], result["prev_logprobs"])),
            "logprob_max_abs_gap": (out["logprobs"] - result["prev_logprobs"]).abs().max().item(),
            "value_max_abs_gap": (out["values"] - result["prev_values"]).abs().max().item(),
            "entropy_finite": bool(torch.isfinite(out["entropy"]).all()),
            "fixed_per_step": [int((result["forward_inputs"]["fixed_step"][0] == s).sum()) for s in range(2)],
        }
    print("REPORT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
