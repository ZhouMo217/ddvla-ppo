"""Per training step / mini-batch summary of a KL trace dir (``DDVLA_KL_TRACE_DIR``, see src/ddvla_ppo/kl_trace.py).

    python3 scripts/diag/klsum.py runs/diag/kltrace-<name>

One line per (step, mini-batch): number of micro-batch rows over all ranks, how many have a nonzero ratio (all-masked
micro-batches log 0 and are excluded from the means), mean approx_kl, mean |ratio-1|, mean clip fraction, and the max
|ratio-1| of any micro-batch. Mini-batch 0 of every step must show |r-1| = 0 exactly (same weights as the rollout).
"""

import glob
import json
import os
import sys
from collections import defaultdict


def main() -> None:
    rows = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(sys.argv[1], "kl-rank*.jsonl"))):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # line being written
                    continue
                rows[(r["global_step"], r["minibatch"])].append(r)
    for (step, mb), rs in sorted(rows.items()):
        nz = [r for r in rs if r.get("ratio_abs", 0.0) != 0.0]
        use = nz or rs

        def mean(k):
            return sum(r.get(k, 0.0) for r in use) / len(use)

        mx = max(r.get("ratio_abs", 0.0) for r in rs)
        print(
            f"step{step} mb{mb}: micro={len(rs)} nonzero={len(nz)} kl={mean('approx_kl'):.4f} "
            f"|r-1|={mean('ratio_abs'):.3f} clip={mean('clip_fraction'):.3f} max|r-1|={mx:.3f}"
        )


if __name__ == "__main__":
    main()
