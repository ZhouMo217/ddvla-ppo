"""Delete retired SwanLab runs (list approved by the user 2026-11-12; the 2026-11-06 list was executed then).

Kept: ``spatial_ddvla_e0-5k_fp16_96ep`` (weak SFT start, 96 epochs), the ``resume24`` run (good SFT start up
to step 32) and both SFT runs in ``ddvla-ppo-sft``. Everything below belongs to run directories deleted from
``runs/`` on 2026-11-12.

Dry run (default) only prints what matches; ``--delete`` deletes. Each run is matched by run id AND name, so
a stale id can never delete a different run.

    source scripts/net_env.sh && RLinf/.venv/bin/python scripts/maint/swanlab_cleanup.py [--delete]
"""

import sys

import swanlab

WORKSPACE = "ZhouMo217"
TO_DELETE = {
    "ddvla-ppo": {
        "s801lyoaflyiqlnm98l3o": "spatial_ddvla_e0-5k_run3_from48_fp16",
        "vo00b4cs9hr4x4jgmooqg": "spatial_ddvla_e0-50k_fp16_taskw4x5_resume6",
        "k0q5pmnd4ko2wrneyianx": "spatial_ddvla_e0-50k_fp16_taskw4x5_resume4c",
        "ur9s33dtwmu6xkqnt1neu": "spatial_ddvla_e0-50k_fp16_taskw4x5",
        "oy4cdgyis9dbmkjrzletm": "spatial_ddvla_e0-50k_full_fixed3.3e-7_4gpu",
        "hrnu3h6a6t56ed0hotnsw": "spatial_ddvla_e0-50k_full_adaptive_4gpu",
        "nn2jss0ker8rs14embi07": "spatial_ddvla_e0-5k_full_adaptive_run3",
        "ur99vk91p7khmqrx6xm73": "spatial_ddvla_e0-5k_full_lr1e-6_run2",
        "trvzms8mb5r4wmoi6xt4g": "libero4_ppo_ddvla",
    },
    "ddvla-ppo-debug": {
        "2kypo7gxrpw5wsv1zewi9": "smoke_fp16_taskw_lr1.0e-6",
        "fwxspsz5xr28cg1jmgbqq": "smoke_fp16_taskw_lr1.0e-6",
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
