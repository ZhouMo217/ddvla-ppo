"""A/B parity, part A (environment A): dump DDVLA reference inputs and logits.

Same untrained weights as ``ddvla_decode_check.py`` (openvla-7b + ``<mask>`` + seeded random proprio
projector), fp32. Saves to ``runs/ab_parity/ref.pt``:

- the raw LIBERO observation (256x256 images, 8-dim state, task) that RLinf's env would emit;
- DDVLA's own preprocessing of it (``pixel_values``, prompt ``input_ids``, normalized proprio);
- DDVLA's ``tokens_to_logits`` output for an all-mask input and a partially fixed input;
- the proprio projector weights, so part B can load identical ones.

Run from the repo root:
    CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
        third_party/DiscreteDiffusionVLA/.venv/bin/python scripts/smoke/ab_parity_dump.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ddvla_decode_check as chk  # noqa: E402  (sets sys.path, LIBERO_CONFIG_PATH)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ddvla_ppo.decoding import DecodeConfig, decode  # noqa: E402

OUT_DIR = os.path.join(chk.ROOT, "runs", "ab_parity")


def raw_observation():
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
    state = np.concatenate((obs["robot0_eef_pos"], chk.quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
    return chk.get_libero_image(obs), chk.get_libero_wrist_image(obs), state, task.language


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    processor, vla, proprio_projector = chk.load_model()
    main_img, wrist_img, state, task = raw_observation()
    obs = {
        "full_image": chk.resize_image_for_policy(main_img, 224),
        "wrist_image": chk.resize_image_for_policy(wrist_img, 224),
        "state": state.copy(),
    }
    inputs, proprio = chk.model_inputs(processor, vla, obs, task, torch.float32)
    input_ids = inputs["input_ids"]
    if input_ids[0, -1] != 29871:  # predict_action appends the prompt-end token the same way
        input_ids = torch.cat([input_ids, torch.tensor([[29871]], device=input_ids.device)], dim=1)

    cap = chk.capture_closure(vla, proprio_projector, inputs, proprio, seed=0)
    cfg = DecodeConfig(num_steps=2, vocab_size=vla.vocab_size, mask_token_id=vla.config.mask_token_id)
    with torch.inference_mode():
        out = decode(cap["fn"], 1, chk.L, cfg, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
        x_mask = torch.full((1, chk.L), cfg.mask_token_id, dtype=torch.long, device="cuda")
        x_step1 = torch.where(out.fixed_step < 1, out.tokens, x_mask)
        logits_mask, _ = cap["fn"](x_mask)
        logits_step1, _ = cap["fn"](x_step1)

    torch.save(
        {
            "main_image": main_img,
            "wrist_image": wrist_img,
            "state": state,
            "task": task,
            "input_ids": input_ids.cpu(),
            "pixel_values": inputs["pixel_values"].float().cpu(),
            "proprio": torch.as_tensor(proprio, dtype=torch.float32),
            "x_mask": x_mask.cpu(),
            "x_step1": x_step1.cpu(),
            "logits_mask": logits_mask.float().cpu(),
            "logits_step1": logits_step1.float().cpu(),
            "proprio_projector": {k: v.cpu() for k, v in proprio_projector.state_dict().items()},
            "mask_token_id": cfg.mask_token_id,
        },
        os.path.join(OUT_DIR, "ref.pt"),
    )
    torch.save(proprio_projector.state_dict(), os.path.join(OUT_DIR, "proprio_projector--0_checkpoint.pt"))
    print(f"DUMPED {OUT_DIR}/ref.pt prompt_len={input_ids.shape[1]} fixed_at_step0={int((out.fixed_step == 0).sum())}")


if __name__ == "__main__":
    main()
