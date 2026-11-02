"""GPU check of ``ddvla_ppo.decoding`` on the real DDVLA architecture (environment A, 1 GPU).

Weights: ``openvla-7b`` base plus DDVLA's ``<mask>`` token and a randomly initialized proprio
projector, i.e. DDVLA's SFT starting point. The policy is not trained, so actions are meaningless;
the checks are about decoding logic and numerics, not quality.

1. parity: fp32 model, DDVLA's own settings (K=12, full text vocab, T=1). DDVLA's
   ``predict_action`` is run with ``parallel_decode.decode`` wrapped to capture its
   ``tokens_to_logits`` closure; our ``decode`` is then run on the same closure from the same
   RNG state and must produce identical tokens.
2. zero-update: K=2, action bins only. Rollout log-probs from ``decode`` must equal the teacher-forced
   ``recompute_logprobs`` on the same closure, in fp32 and bf16.
3. timing of one denoising forward in bf16.

Run from the repo root:
    CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
        third_party/DiscreteDiffusionVLA/.venv/bin/python scripts/smoke/ddvla_decode_check.py
"""

import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DDVLA = os.path.join(ROOT, "third_party", "DiscreteDiffusionVLA")
sys.path[:0] = [DDVLA, os.path.join(ROOT, "src")]
# Each venv keeps its own LIBERO path config; ~/.libero may point at another venv's copy
# when this interpreter is run without sourcing its activate script.
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(sys.prefix, ".libero"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor  # noqa: E402

import prismatic.extern.hf.modeling_prismatic as modeling  # noqa: E402
from experiments.robot.libero.libero_utils import get_libero_image, get_libero_wrist_image, quat2axisangle  # noqa: E402
from experiments.robot.openvla_utils import normalize_proprio, prepare_images_for_vla, resize_image_for_policy  # noqa: E402
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig  # noqa: E402
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction  # noqa: E402
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor  # noqa: E402
from prismatic.models.projectors import ProprioProjector  # noqa: E402
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM  # noqa: E402

from ddvla_ppo.decoding import DecodeConfig, decode, recompute_logprobs  # noqa: E402

BASE = os.path.join(ROOT, "models", "openvla-7b")
# The base model has no LIBERO statistics; borrow the Spatial ones only to normalize proprio and
# unnormalize actions so that predict_action runs end to end.
STATS = os.path.join(ROOT, "models", "Openvla-oft-SFT-libero-spatial-traj1", "dataset_statistics.json")
UNNORM_KEY = "libero_spatial_no_noops"
L = NUM_ACTIONS_CHUNK * ACTION_DIM


def load_model():
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
    processor = AutoProcessor.from_pretrained(BASE, trust_remote_code=False)
    processor.tokenizer.add_special_tokens({"mask_token": "<mask>"})
    config = AutoConfig.from_pretrained(BASE, trust_remote_code=False)
    config.set_mask_token_id(processor.tokenizer.mask_token_id)
    config.set_dicrete_diffusion()
    vla = AutoModelForVision2Seq.from_pretrained(
        BASE, config=config, torch_dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=False
    ).cuda().eval()
    vla.vision_backbone.set_num_images_in_input(2)
    with open(STATS) as f:
        vla.norm_stats.update(json.load(f))
    torch.manual_seed(0)
    proprio_projector = ProprioProjector(llm_dim=vla.llm_dim, proprio_dim=PROPRIO_DIM).cuda().eval()
    return processor, vla, proprio_projector


def libero_observation():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(0)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(0)[0])
    for _ in range(10):
        obs, *_ = env.step([0, 0, 0, 0, 0, 0, -1])
    env.close()
    return {
        "full_image": resize_image_for_policy(get_libero_image(obs), 224),
        "wrist_image": resize_image_for_policy(get_libero_wrist_image(obs), 224),
        "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
    }, task.language


def model_inputs(processor, vla, obs, task_label, dtype):
    """Same preprocessing as DDVLA's ``get_vla_action``, with the dtype as a parameter."""

    class Cfg:
        center_crop = True

    images = prepare_images_for_vla([obs["full_image"], obs["wrist_image"]], Cfg)
    prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"
    inputs = processor(prompt, images[0]).to("cuda", dtype=dtype)
    wrist = processor(prompt, images[1]).to("cuda", dtype=dtype)
    inputs["pixel_values"] = torch.cat([inputs["pixel_values"], wrist["pixel_values"]], dim=1)
    proprio = normalize_proprio(obs["state"], vla.norm_stats[UNNORM_KEY]["proprio"])
    return inputs, proprio


def capture_closure(vla, proprio_projector, inputs, proprio, seed):
    """Run DDVLA's predict_action once; return its tokens_to_logits closure and final tokens."""
    captured = {}
    original = modeling.parallel_decode.decode

    def wrapper(**kwargs):
        captured["fn"] = kwargs["tokens_to_logits"]
        captured["init_ids"] = kwargs["init_ids"].clone()
        final_iters, hidden = original(**kwargs)
        captured["tokens"] = final_iters[:, -1].clone()
        return final_iters, hidden

    modeling.parallel_decode.decode = wrapper
    try:
        torch.manual_seed(seed)
        with torch.inference_mode():
            vla.predict_action(
                **inputs,
                unnorm_key=UNNORM_KEY,
                do_sample=False,
                proprio=proprio,
                proprio_projector=proprio_projector,
                use_discrete_diffusion=True,
            )
    finally:
        modeling.parallel_decode.decode = original
    return captured


def main():
    assert torch.cuda.is_available(), "this check needs one GPU"
    processor, vla, proprio_projector = load_model()
    obs, task_label = libero_observation()
    mask_id = vla.config.mask_token_id
    report = {"mask_token_id": mask_id, "vocab_size": vla.vocab_size, "L": L}

    # 1. Parity with DDVLA's decode on its own settings, fp32.
    inputs, proprio = model_inputs(processor, vla, obs, task_label, torch.float32)
    full_cfg = DecodeConfig(num_steps=12, vocab_size=vla.vocab_size, mask_token_id=mask_id, action_vocab_only=False)
    parity = []
    for seed in (0, 1, 2):
        cap = capture_closure(vla, proprio_projector, inputs, proprio, seed)
        assert torch.all(cap["init_ids"] == mask_id), "DDVLA should start from an all-mask action sequence"
        torch.manual_seed(seed)
        with torch.inference_mode():
            ours = decode(cap["fn"], 1, L, full_cfg, device="cuda")
        parity.append(bool(torch.equal(ours.tokens, cap["tokens"])))
    report["parity_fp32_K12_full_vocab"] = parity

    # 2. Zero-update check, K=2, action bins only, fp32 then bf16.
    rollout_cfg = DecodeConfig(num_steps=2, vocab_size=vla.vocab_size, mask_token_id=mask_id, action_vocab_only=True)
    for dtype in (torch.float32, torch.bfloat16):
        vla.to(dtype)
        proprio_projector.to(dtype)
        inputs, proprio = model_inputs(processor, vla, obs, task_label, dtype)
        cap = capture_closure(vla, proprio_projector, inputs, proprio, seed=0)
        with torch.inference_mode():
            out = decode(cap["fn"], 1, L, rollout_cfg, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
            recomputed, _, _ = recompute_logprobs(cap["fn"], out.tokens, out.fixed_step, rollout_cfg)
        gap = (recomputed - out.logprobs).abs()
        name = str(dtype).split(".")[-1]
        report[f"zero_update_K2_{name}"] = {
            "bitwise_equal": bool(torch.equal(recomputed, out.logprobs)),
            "max_abs_gap": gap.max().item(),
            "joint_gap": (recomputed - out.logprobs).sum().abs().item(),
            "fixed_per_step": [int((out.fixed_step == s).sum()) for s in range(2)],
            "tokens_in_action_bins": bool(torch.all(out.tokens >= vla.vocab_size - 256).item()),
        }

    # 3. Timing of one denoising forward, bf16.
    with torch.inference_mode():
        x = torch.full((1, L), mask_id, dtype=torch.long, device="cuda")
        for _ in range(3):
            cap["fn"](x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            cap["fn"](x)
        torch.cuda.synchronize()
    report["bf16_forward_ms_batch1"] = round((time.perf_counter() - t) / 10 * 1000, 1)

    print("REPORT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
