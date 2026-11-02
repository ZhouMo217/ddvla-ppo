"""CPU 渲染下的 LIBERO-Spatial 冒烟：建环境、加载固定初始状态、走几步零动作。

用法：MUJOCO_GL=osmesa python libero_sim_smoke.py
"""

import os
import sys
import time
# Each venv keeps its own LIBERO path config; ~/.libero may point at another venv's copy
# when this interpreter is run without sourcing its activate script.
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(sys.prefix, ".libero"))

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
print("suite tasks:", suite.n_tasks)
task = suite.get_task(0)
init_states = suite.get_task_init_states(0)
print("task0:", task.language, "| init states:", len(init_states))

bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
env.seed(0)
env.reset()
obs = env.set_init_state(init_states[0])
t0 = time.time()
for _ in range(10):
    obs, reward, done, info = env.step(np.zeros(7))
dt = time.time() - t0
print("agentview", obs["agentview_image"].shape, "wrist", obs["robot0_eye_in_hand_image"].shape)
print("eef_pos", np.round(obs["robot0_eef_pos"], 3), "reward", reward, "done", done)
print(f"10 steps in {dt:.2f}s; image mean {obs['agentview_image'].mean():.1f}")
env.close()
print("SMOKE_OK")
