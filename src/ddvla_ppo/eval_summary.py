"""Summarize per-episode LIBERO eval records written by ``ddvla_ppo.eval_episodes``.

usage: python -m ddvla_ppo.eval_summary <eval_run_dir>
Reads <eval_run_dir>/<suite>/episodes/*.jsonl, checks every suite has 500 distinct (task, trial) episodes
(10 tasks x 50 initial states), and writes summary.json plus a per-suite / per-task table to stdout.
"""

import collections
import glob
import json
import os
import sys


def main() -> None:
    run = sys.argv[1]
    rows = []
    for f in sorted(glob.glob(os.path.join(run, "*", "episodes", "*.jsonl"))):
        with open(f) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    by_suite = collections.defaultdict(dict)
    for r in rows:
        by_suite[r["suite"]][(r["task_id"], r["trial_id"])] = r
    summary = {"suites": {}}
    for suite, eps in sorted(by_suite.items()):
        per_task = collections.defaultdict(lambda: [0, 0])
        for (task, _), r in eps.items():
            per_task[task][0] += int(r["success"])
            per_task[task][1] += 1
        n, k = len(eps), sum(int(r["success"]) for r in eps.values())
        summary["suites"][suite] = {
            "episodes": n,
            "successes": k,
            "success_rate": k / n if n else None,
            "complete": n == 500,
            "per_task": {t: {"successes": s, "episodes": m} for t, (s, m) in sorted(per_task.items())},
        }
        flag = "" if n == 500 else f"  <-- expected 500 episodes, found {n}"
        print(f"{suite:16s} {k:4d}/{n:<4d} = {100 * k / max(n, 1):5.1f}%{flag}")
        print("   per task: " + " ".join(f"{t}:{s}/{m}" for t, (s, m) in sorted(per_task.items())))
    rates = [v["success_rate"] for v in summary["suites"].values() if v["success_rate"] is not None]
    if rates:
        summary["mean_success_rate"] = sum(rates) / len(rates)
        print(f"{'mean over suites':16s} {100 * summary['mean_success_rate']:5.1f}%")
    with open(os.path.join(run, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
