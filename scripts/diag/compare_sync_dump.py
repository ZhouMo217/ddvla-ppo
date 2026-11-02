"""Compare actor vs rollout weight dumps written by ``ddvla_ppo.sync_dump``.

usage: python scripts/diag/compare_sync_dump.py <dump_dir> [sync_index ...]
Prints, per sync, how many keys match exactly and the worst mismatching keys.
"""

import sys
from pathlib import Path

import torch


def main() -> None:
    d = Path(sys.argv[1])
    idxs = [int(x) for x in sys.argv[2:]] or sorted(
        int(p.stem.removeprefix("actor_sync")) for p in d.glob("actor_sync*.pt")
    )
    for i in idxs:
        a = torch.load(d / f"actor_sync{i}.pt", map_location="cpu")
        r = torch.load(d / f"rollout_sync{i}.pt", map_location="cpu")
        only_a, only_r = sorted(set(a) - set(r)), sorted(set(r) - set(a))
        rows = []
        for k in sorted(set(a) & set(r)):
            x, y = a[k], r[k]
            if x.shape != y.shape:
                rows.append((float("inf"), k, f"shape {tuple(x.shape)} vs {tuple(y.shape)}"))
                continue
            diff = (x.float() - y.float()).abs().max().item()
            rows.append((diff, k, f"{x.dtype} vs {y.dtype}, |actor|max={x.float().abs().max().item():.3g}"))
        bad = [row for row in rows if row[0] != 0]
        print(f"== sync {i}: {len(rows)} common keys, {len(rows) - len(bad)} exact, {len(bad)} differ; "
              f"actor-only {len(only_a)}, rollout-only {len(only_r)}")
        for k in only_a[:5]:
            print("   actor-only:", k)
        for k in only_r[:5]:
            print("   rollout-only:", k)
        for diff, k, info in sorted(bad, reverse=True)[:15]:
            print(f"   {diff:.3e}  {k}  ({info})")


if __name__ == "__main__":
    main()
