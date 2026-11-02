"""LIBERO CPU 渲染（OSMesa）吞吐基准：找出评测时间花在哪、各项优化值多少。

不起 Ray、不加载模型，动作用零向量（只测仿真与渲染，与策略无关）。测两部分：

1. single：单个环境，分别计时
   - 物理步（关掉相机 observable）
   - 带渲染的步（2 相机 256×256）
   - reset + set_init_state
2. sweep：N 个进程 × LP_NUM_THREADS 组合，每个进程独立跑 STEPS 步，
   比较“每步都渲染”与“每 8 步渲染一次”（对应 skip_intermediate_renders）的总吞吐。

用法（环境 B）：
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python bench_libero_cpu_render.py single
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python bench_libero_cpu_render.py sweep \
        --procs 32,64,96,128,192 --lp-threads 1,2,4 --steps 400
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
# Each venv keeps its own LIBERO path config; ~/.libero may point at another venv's copy
# when this interpreter is run without sourcing its activate script.
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(sys.prefix, ".libero"))

CAMERA_OBS = ("agentview_image", "robot0_eye_in_hand_image")
CHUNK = 8


def make_env(task_id: int = 0):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(0)
    env.reset()
    env.set_init_state(suite.get_task_init_states(task_id)[0])
    return env, suite.get_task_init_states(task_id)


def set_cameras(env, enabled: bool) -> None:
    rob = env
    while hasattr(rob, "env"):
        rob = rob.env
    for name in CAMERA_OBS:
        if name in rob._observables:
            rob._observables[name]._enabled = enabled


def run_single(args) -> dict:
    import numpy as np

    env, init_states = make_env()
    zero = np.zeros(7)
    for _ in range(5):
        env.step(zero)

    def timed_steps(n):
        t = time.perf_counter()
        for _ in range(n):
            env.step(zero)
        return (time.perf_counter() - t) / n * 1000

    set_cameras(env, False)
    physics_ms = timed_steps(args.steps)
    set_cameras(env, True)
    render_ms = timed_steps(args.steps)

    t = time.perf_counter()
    n_reset = 10
    for i in range(n_reset):
        env.reset()
        env.set_init_state(init_states[i % len(init_states)])
    reset_ms = (time.perf_counter() - t) / n_reset * 1000
    env.close()
    return {
        "physics_only_ms_per_step": round(physics_ms, 2),
        "with_render_ms_per_step": round(render_ms, 2),
        "render_ms_per_step": round(render_ms - physics_ms, 2),
        "reset_set_init_state_ms": round(reset_ms, 1),
    }


def _sweep_worker(steps: int, render_every: int, barrier, out_q) -> None:
    import numpy as np

    env, _ = make_env()
    zero = np.zeros(7)
    barrier.wait()
    t = time.perf_counter()
    for i in range(steps):
        render = render_every == 1 or (i % render_every == render_every - 1)
        set_cameras(env, render)
        env.step(zero)
    out_q.put(time.perf_counter() - t)
    env.close()


def run_sweep(args) -> list:
    ctx = mp.get_context("spawn")
    results = []
    for lp in [int(x) for x in args.lp_threads.split(",")]:
        for n in [int(x) for x in args.procs.split(",")]:
            for render_every in (1, CHUNK):
                os.environ["LP_NUM_THREADS"] = str(lp)
                os.environ["OMP_NUM_THREADS"] = "1"
                os.environ["MKL_NUM_THREADS"] = "1"
                barrier = ctx.Barrier(n)
                out_q = ctx.Queue()
                procs = [
                    ctx.Process(target=_sweep_worker, args=(args.steps, render_every, barrier, out_q))
                    for _ in range(n)
                ]
                for p in procs:
                    p.start()
                times = [out_q.get() for _ in range(n)]
                for p in procs:
                    p.join()
                wall = max(times)
                row = {
                    "procs": n,
                    "lp_threads": lp,
                    "render_every": render_every,
                    "steps_per_s_total": round(n * args.steps / wall, 1),
                    "ms_per_step_per_env": round(wall / args.steps * 1000, 2),
                }
                print(json.dumps(row), flush=True)
                results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["single", "sweep"])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--procs", default="32,64,96,128,192")
    parser.add_argument("--lp-threads", default="1,2,4")
    args = parser.parse_args()
    assert os.environ.get("MUJOCO_GL") == "osmesa", (
        f"expected MUJOCO_GL=osmesa, found {os.environ.get('MUJOCO_GL')!r}"
    )
    if args.mode == "single":
        print(json.dumps(run_single(args)), flush=True)
    else:
        run_sweep(args)


if __name__ == "__main__":
    main()
