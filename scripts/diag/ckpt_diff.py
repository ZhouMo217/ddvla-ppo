"""Compare a PPO actor checkpoint (RLinf full_weights.pt) with its SFT start, module by module.

Answers "which parameters did RL actually change, and by how much": for each module group, the fraction of
elements that differ and the mean |delta| / mean |w|. A LoRA run leaves the backbone untouched; a full-param run
changes every group; bf16 master weights show up as a low changed fraction (small updates rounded away).

    python scripts/diag/ckpt_diff.py <sft_ckpt_dir> <full_weights.pt> [--proprio <proprio_projector*.pt>]
"""

import argparse
import collections
import glob
import os
import re

import torch
from safetensors.torch import load_file


def group_of(key: str) -> str:
    m = re.search(r"layers\.(\d+)\.", key)
    if "value_head" in key:
        return "value_head"
    if "proprio" in key:
        return "proprio_projector"
    if "vision_backbone" in key:
        return "vision_backbone"
    if "projector" in key:
        return "projector"
    if m:
        i = int(m.group(1))
        return f"llm.layers.{i // 8 * 8:02d}-{i // 8 * 8 + 7:02d}"
    if "embed_tokens" in key:
        return "llm.embed_tokens"
    if "lm_head" in key:
        return "llm.lm_head"
    return "llm.other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sft_dir")
    ap.add_argument("ckpt")
    args = ap.parse_args()

    base = {}
    for f in sorted(glob.glob(os.path.join(args.sft_dir, "model-*.safetensors"))):
        base.update(load_file(f))
    for f in glob.glob(os.path.join(args.sft_dir, "proprio_projector*checkpoint.pt")):
        for k, v in torch.load(f, map_location="cpu").items():
            base["proprio_projector." + k.removeprefix("module.")] = v
    new = torch.load(args.ckpt, map_location="cpu")
    print(f"base tensors {len(base)}, checkpoint tensors {len(new)}")

    stats = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])  # numel, changed, sum|d|, sum|w|
    missing = []
    for k, v in new.items():
        b = base.get(k)
        if b is None:
            missing.append(k)
            s = stats[group_of(k) + " (new)"]
            s[0] += v.numel()
            continue
        assert b.shape == v.shape, (k, b.shape, v.shape)
        d = v.float() - b.float()
        s = stats[group_of(k)]
        s[0] += v.numel()
        s[1] += int((d != 0).sum())
        s[2] += float(d.abs().sum())
        s[3] += float(b.float().abs().sum())
    print(f"checkpoint keys not in base: {len(missing)} {missing[:5]}")
    print(f"base keys not in checkpoint: {len(set(base) - set(new))} {sorted(set(base) - set(new))[:5]}")
    print(f"{'group':28s} {'numel':>14s} {'changed':>9s} {'mean|d|':>10s} {'mean|d|/mean|w|':>16s}")
    for g in sorted(stats):
        n, c, sd, sw = stats[g]
        rel = sd / sw if sw else float("nan")
        print(f"{g:28s} {n:14,d} {c / n:9.2%} {sd / n:10.2e} {rel:16.2e}")


if __name__ == "__main__":
    main()
