"""Delete smoke / interrupted SwanLab runs (list approved by the user 2026-11-06).

Dry run (default) only prints what matches; ``--delete`` deletes. Each run is matched by run id AND name, so
a stale id can never delete a different run.

    source scripts/net_env.sh && RLinf/.venv/bin/python scripts/maint/swanlab_cleanup.py [--delete]
"""

import sys

import swanlab

WORKSPACE = "ZhouMo217"
TO_DELETE = {
    "ddvla-ppo": {
        "8ap9v94hninsk33w5nnhc": "libero_spatial_ppo_ddvla_pilot",
        "5j9lwk8kfnnydv7jiolvt": "libero_spatial_ppo_ddvla_pilot",
        "oxltntvuenog1l528yh7f": "libero_spatial_ppo_ddvla_pilot",
        "oe20928j2y4x36e7kovnq": "libero_spatial_ppo_ddvla_pilot",
        "90enwahq479q0qr4gemjh": "libero4_ppo_ddvla_lr1e-5",
        "21873n0juyrhqr4vuux1b": "libero10_ppo_ddvla_lr1e-5",
        "9runirpavgmwsuepvg5t1": "spatial_smoke",
        "wkhs7lvkym6ghawfxonix": "spatial_smoke2_detach",
        "tkvpjyimupdcyfbwhqyj2": "spatial_smoke3_fp32",
        "71scsm2qddfvi3dmuhl0w": "spatial_smoke3_fp32",
        "spl3jwxz33hk9sasu32rx": "spatial_ddvla_e0-5k_full_run1",
        "71c6rnlcj0m49uitp86c3": "spatial_ddvla_e0-50k_full_adaptive",
    },
    "ddvla-ppo-sft": {
        "86ptxeldlw1o14lkwgzdc": "ft+smoke-ddvla",
        "ppzierf2ojiwu7hs3p95n": "ft+smoke-ddvla",
        "qgfa048yy4p89d9pdwfdd": "ft+smoke-oft",
        "79vaiou8l039l5be0wsfg": "ft+smoke-oft",
        "q0u1475s2z8xyro7wlz5x": "ft+E0-ddvla-libero4-20261103-1432",
    },
}


def main() -> None:
    delete = "--delete" in sys.argv[1:]
    api = swanlab.Api()
    done = 0
    for project, ids in TO_DELETE.items():
        for run in api.runs(f"{WORKSPACE}/{project}"):
            if run.run_id not in ids:
                continue
            if run.name != ids[run.run_id]:
                print(f"SKIP {project} {run.run_id}: name {run.name!r} != expected {ids[run.run_id]!r}")
                continue
            if delete:
                # swanlab 0.10: delete() without commit=True only prints a warning and deletes nothing.
                try:
                    ok = run.delete(commit=True)
                except Exception as exc:  # report and continue with the rest
                    ok, err = False, exc
                else:
                    err = None
                if not ok:
                    print(f"FAILED {project} {run.run_id} {run.name}: {err!r}")
                    continue
            done += 1
            print(f"{'deleted' if delete else 'would delete'} {project} {run.run_id} {run.name}")
    total = sum(len(v) for v in TO_DELETE.values())
    print(f"{done}/{total} {'deleted' if delete else 'matched (dry run; pass --delete)'}")
    for project in TO_DELETE:
        names = [r.name for r in sorted(api.runs(f"{WORKSPACE}/{project}"), key=lambda r: str(r.created_at))]
        print(f"now in {project}: {names}")


if __name__ == "__main__":
    main()
