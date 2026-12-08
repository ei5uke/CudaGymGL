"""Steps/sec through Python: our CUDA VectorEnv vs Gymnasium SyncVectorEnv. CSV on stdout.
Usage: python bench/bench_python.py [env ids, default all]"""
import os
import sys
import time

import numpy as np
import gymnasium as gym

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cudagym import CudaVecEnv

MIN_TIME = 0.5  # Seconds per measurement
GYM_ID = {0: "CartPole-v1", 1: "Acrobot-v1", 2: "MountainCar-v0"}


def rate(env, n, na):
    """Environment steps per second with random actions."""
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    steps, t0 = 0, time.perf_counter()
    while (t := time.perf_counter() - t0) < MIN_TIME:
        env.step(rng.integers(na, size=n))
        steps += 1
    env.close()
    return steps * n / t


print("env,N,backend,steps_per_sec")
ids = [int(x) for x in sys.argv[1:]] or [0, 1, 2]
for env_id, name in enumerate(["CartPole", "Acrobot", "MountainCar"]):
    if env_id not in ids:
        continue
    for e in range(6):
        n = 10**e
        na = 2 if env_id == 0 else 3
        rows = [("cuda_python", lambda: CudaVecEnv(name, n))]
        # SyncVectorEnv: one Python object per instance (~5 KB, ~0.3 ms to create each)
        rows.append(("gym_sync", lambda: gym.make_vec(GYM_ID[env_id], num_envs=n, vectorization_mode="sync")))
        for backend, make in rows:
            print(f"{env_id},{n},{backend},{rate(make(), n, na):.4e}", flush=True)
