"""Gymnasium VectorEnv wrapper around libcudagym.so (CUDA environments).

    env = CudaVecEnv("CartPole", num_envs=4096)
    obs, info = env.reset(seed=0)
    obs, rew, term, trunc, info = env.step(actions)

Episodes auto-reset in the same step (AutoresetMode.SAME_STEP); the final
observation of a finished episode is not returned. One instance per process.
"""
import ctypes
import os

import numpy as np
import gymnasium as gym
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

ENVS = {"CartPole": 0, "Acrobot": 1, "MountainCar": 2}

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libcudagym.so"))
_f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
_lib.cg_make.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint]
_lib.cg_reset.argtypes = [ctypes.c_uint, _f32]
_lib.cg_step.argtypes = [_i32, _f32, _f32, _u8, _u8]
_lib.cg_set_state.argtypes = [_f32]


class CudaVecEnv(VectorEnv):
    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(self, name, num_envs, seed=0):
        self.env_id = ENVS[name]
        self.num_envs = num_envs
        odim = _lib.cg_obs_dim(self.env_id)
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (odim,), np.float32)
        self.single_action_space = gym.spaces.Discrete(_lib.cg_num_actions(self.env_id))
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self._obs = np.zeros((num_envs, odim), np.float32)
        self._rew = np.zeros(num_envs, np.float32)
        self._term = np.zeros(num_envs, np.uint8)
        self._trunc = np.zeros(num_envs, np.uint8)
        _lib.cg_make(self.env_id, num_envs, seed)

    def reset(self, *, seed=None, options=None):
        _lib.cg_reset(0 if seed is None else seed, self._obs)
        return self._obs.copy(), {}

    def step(self, actions):
        act = np.ascontiguousarray(actions, dtype=np.int32)
        _lib.cg_step(act, self._obs, self._rew, self._term, self._trunc)
        return (self._obs.copy(), self._rew.copy(),
                self._term.astype(bool), self._trunc.astype(bool), {})

    def set_state(self, state):
        """Load raw physics state (num_envs x state_dim); used by tests."""
        _lib.cg_set_state(np.ascontiguousarray(state, dtype=np.float32))

    def close(self, **kwargs):
        _lib.cg_free()
