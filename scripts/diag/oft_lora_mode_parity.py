"""Diagnostic: with the post-update LoRA weights, does OFT's training forward reproduce rollout logprobs?

Single process, one GPU. Builds the actor model of ``configs/diag_oft_lora_sync.yaml`` (official RLinf
``openvla_oft`` + LoRA, bf16), loads the trainable tensors dumped by ``ddvla_ppo.sync_dump`` after the
first update (nonzero LoRA B), samples a rollout with ``predict_action_batch`` on a synthetic batch,
then recomputes ``prev_logprobs`` with ``default_forward`` under the conditions that differ between
RLinf's rollout and actor workers: eval/train mode, bf16 autocast, gradient checkpointing, micro
batch size. Repeats with LoRA B zeroed as the control (the step-1 situation, where the gap was 0).

usage (repo root): CUDA_VISIBLE_DEVICES=4 RLinf/.venv/bin/python scripts/diag/oft_lora_mode_parity.py \
    runs/diag_sync_dump/actor_sync1.pt [--no-reduced-bf16] [--lora-fp32]
"""

import contextlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "RLinf")]
os.environ.setdefault("EMBODIED_PATH", os.path.join(ROOT, "RLinf", "examples", "embodiment"))

import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402


def main() -> None:
    dump = torch.load(sys.argv[1], map_location="cpu")
    opts = set(sys.argv[2:])
    if "--no-reduced-bf16" in opts:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with initialize_config_dir(config_dir=os.path.join(ROOT, "configs"), version_base="1.1"):
        cfg = compose(config_name="diag_oft_lora_sync")
    mcfg = OmegaConf.merge(cfg.actor.model, cfg.rollout.model)
    with open_dict(mcfg):
        mcfg.load_to_device = False
    from rlinf.models import get_model

    model = get_model(mcfg).cuda()
    missing, unexpected = model.load_state_dict({k: v for k, v in dump.items()}, strict=False)
    assert not unexpected, unexpected[:5]
    assert not (set(dump) & set(missing))
    if "--lora-fp32" in opts:
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()
    print("options", sorted(opts), flush=True)
    print("loaded", len(dump), "tensors; lora_B absmax",
          max(v.float().abs().max().item() for k, v in dump.items() if "lora_B" in k), flush=True)

    B = 8
    g = torch.Generator().manual_seed(0)
    obs = {
        "main_images": torch.randint(0, 256, (B, 256, 256, 3), generator=g, dtype=torch.uint8),
        "wrist_images": torch.randint(0, 256, (B, 256, 256, 3), generator=g, dtype=torch.uint8),
        "states": torch.randn(B, 8, generator=g),
        "task_descriptions": ["pick up the black bowl and place it on the plate"] * B,
    }
    sp = cfg.rollout.sampling_params
    kw = {"temperature": sp.temperature_train, "top_k": sp.top_k}

    def run(tag, report):
        model.eval()
        torch.manual_seed(0)
        with torch.no_grad():
            _, res = model.predict_action_batch(
                env_obs={k: (v.clone() if torch.is_tensor(v) else v) for k, v in obs.items()},
                do_sample=True, temperature=sp.temperature_train, top_k=sp.top_k, top_p=sp.top_p,
            )
        ref = res["prev_logprobs"].float().cpu()
        fi = res["forward_inputs"]

        def recompute(train, autocast, gc, mb, grad=False, shuffle=False):
            model.train(train)
            if gc:
                model.gradient_checkpointing_enable()
            outs = []
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else contextlib.nullcontext()
            order = torch.randperm(B, generator=torch.Generator().manual_seed(1)) if shuffle else torch.arange(B)
            with torch.set_grad_enabled(grad), ctx:
                for s in range(0, B, mb):
                    idx = order[s:s + mb]
                    part = {k: (v[idx.to(v.device)] if torch.is_tensor(v) else v) for k, v in fi.items()}
                    outs.append(model(forward_inputs=part, compute_logprobs=True, compute_entropy=False,
                                      compute_values=False, use_cache=False, **kw)["logprobs"].float().cpu())
            if gc:
                model.gradient_checkpointing_disable()
            model.eval()
            d = (torch.cat(outs) - ref[order]).abs()
            return {"mean_abs": d.mean().item(), "max_abs": d.max().item()}

        for name, args in {
            "eval_fullbatch": (False, False, False, B),
            "eval_mb1": (False, False, False, 1),
            "train_fullbatch": (True, False, False, B),
            "train_autocast": (True, True, False, B),
            "train_autocast_gc_mb4": (True, True, True, 4),
            # the actor's training forward when its micro batch matches the rollout batch
            "train_autocast_gc_fullbatch_grad_shuffled": (True, True, True, B, True, True),
        }.items():
            report[f"{tag}/{name}"] = recompute(*args)
            print(tag, name, report[f"{tag}/{name}"], flush=True)

    report = {}
    run("lora_trained", report)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.zero_()
    run("lora_B_zero", report)
    print("REPORT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
