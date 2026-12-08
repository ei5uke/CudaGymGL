"""Correctness checks: CUDA envs vs Gymnasium. Run: python tests/test_envs.py"""
import os
import sys

import numpy as np
import gymnasium as gym

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cudagym import CudaVecEnv


def max_error_vs_gym(name, gym_id, nseeds=20, nsteps=50, policy=None):
    """Same start state and actions in both (random unless policy(obs) given);
    return max |obs difference| before termination and the number of terminations."""
    ours = CudaVecEnv(name, 1)
    rng = np.random.default_rng(0)
    worst, nterm = 0.0, 0
    for seed in range(nseeds):
        ref = gym.make(gym_id).unwrapped
        ref.reset(seed=seed)
        ours.set_state(np.array(ref.state)[None])
        o_ref = np.array(ref.state, np.float32)
        for _ in range(nsteps):
            a = policy(o_ref) if policy else int(rng.integers(ref.action_space.n))
            o_ref, _, term_ref, _, _ = ref.step(a)
            o, _, term, _, _ = ours.step(np.array([a]))
            assert term[0] == term_ref, f"{name} seed {seed}: termination differs"
            if term_ref:
                nterm += 1
                break
            worst = max(worst, float(np.abs(o[0] - o_ref).max()))
    ours.close()
    return worst, nterm


if __name__ == "__main__":
    err, nterm = max_error_vs_gym("CartPole", "CartPole-v1")
    print(f"CartPole vs Gymnasium: max obs error {err:.1e}, {nterm} terminations matched")
    assert err < 1e-4
    err, nterm = max_error_vs_gym("Acrobot", "Acrobot-v1")
    print(f"Acrobot  vs Gymnasium: max obs error {err:.1e}, {nterm} terminations matched")
    assert err < 1e-3
    # Step 200 hits the time limit and auto-resets, so compare 199 steps
    err, _ = max_error_vs_gym("MountainCar", "MountainCar-v0", nsteps=199)
    pump = lambda o: 2 if o[1] >= 0 else 0  # Push along the velocity: reaches the goal
    err2, nterm = max_error_vs_gym("MountainCar", "MountainCar-v0", nsteps=199, policy=pump)
    print(f"MountainCar vs Gymnasium: max obs error {max(err, err2):.1e}, {nterm} terminations matched")
    assert max(err, err2) < 1e-4 and nterm > 0
    print("All tests passed")
