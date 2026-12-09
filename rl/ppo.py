"""Minimal PPO (CleanRL-style) on our CUDA environments, to test how many parallel
instances RL training actually benefits from.

Usage: python rl/ppo.py <CartPole|Acrobot|MountainCar> <num_envs> <seed>
Prints one CSV line: env,N,seed,solved,env_steps,wall_s,final_return,sim_s,policy_s,update_s
(sim_s = time inside env.step, policy_s = rest of rollout collection, update_s = PPO update)
Training stops when the mean return of the last 100 episodes reaches the
Gymnasium threshold, or when the time/step budget runs out.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cudagym import CudaVecEnv

THRESHOLD = {"CartPole": 475.0, "Acrobot": -100.0, "MountainCar": -110.0}  # Gymnasium reward_threshold
T = 32            # Rollout length per instance per update
EPOCHS = 4        # Passes over each batch
MINIBATCHES = 4   # Minibatches per epoch
LR, GAMMA, LAM, CLIP, ENT, VF = 2.5e-4, 0.99, 0.95, 0.2, 0.01, 0.5
MAX_TIME, MAX_STEPS = 120.0, 200_000_000  # Budget per run (s, env steps)


def mlp(n_in, n_out, std):
    layers = [nn.Linear(n_in, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, n_out)]
    for layer in layers[::2]:
        nn.init.orthogonal_(layer.weight, np.sqrt(2) if layer is not layers[-1] else std)
        nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class RunningNorm:
    """Running mean/variance of observations (as in Stable-Baselines3 VecNormalize)."""

    def __init__(self, dim, dev):
        self.mean, self.var, self.count = torch.zeros(dim, device=dev), torch.ones(dim, device=dev), 1e-4

    def __call__(self, x):
        m, v, k = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d, tot = m - self.mean, self.count + k
        self.mean = self.mean + d * k / tot
        self.var = (self.var * self.count + v * k + d ** 2 * self.count * k / tot) / tot
        self.count = tot
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-10, 10)


def train(name, n, seed, dev="cuda"):
    torch.manual_seed(seed)
    env = CudaVecEnv(name, n, seed=seed)
    od, na = env.single_observation_space.shape[0], env.single_action_space.n
    actor, critic = mlp(od, na, 0.01).to(dev), mlp(od, 1, 1.0).to(dev)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=LR, eps=1e-5)

    norm = RunningNorm(od, dev)
    obs = norm(torch.tensor(env.reset(seed=seed)[0], device=dev))
    buf_o = torch.zeros(T, n, od, device=dev)
    buf_a, buf_lp, buf_r, buf_d, buf_v = (torch.zeros(T, n, device=dev) for _ in range(5))
    ep_ret, recent = np.zeros(n), []
    steps, t0 = 0, time.perf_counter()
    t_sim = t_upd = 0.0  # Time inside env.step and in PPO updates

    while True:
        for t in range(T):  # Collect a rollout: policy on GPU, env step through the wrapper
            with torch.no_grad():
                logits, v = actor(obs), critic(obs).squeeze(-1)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            a_host = a.cpu().numpy()
            ts = time.perf_counter()
            o, r, term, trunc, _ = env.step(a_host)
            t_sim += time.perf_counter() - ts
            done = term | trunc
            buf_o[t], buf_a[t], buf_lp[t], buf_v[t] = obs, a, dist.log_prob(a), v
            buf_r[t], buf_d[t] = torch.tensor(r, device=dev), torch.tensor(done, device=dev, dtype=torch.float32)
            obs = norm(torch.tensor(o, device=dev))
            ep_ret += r
            recent.extend(ep_ret[done])
            ep_ret[done] = 0
        steps += T * n
        recent = recent[-100:]
        mean = np.mean(recent) if len(recent) >= 10 else -np.inf
        wall = time.perf_counter() - t0
        if mean >= THRESHOLD[name] or wall > MAX_TIME or steps > MAX_STEPS:
            env.close()
            return mean >= THRESHOLD[name], steps, wall, mean, t_sim, wall - t_sim - t_upd, t_upd

        tu = time.perf_counter()
        with torch.no_grad():  # Generalized advantage estimation (done = episode ended at that step)
            adv, last = torch.zeros_like(buf_r), 0
            next_v = critic(obs).squeeze(-1)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else buf_v[t + 1]
                delta = buf_r[t] + GAMMA * nv * (1 - buf_d[t]) - buf_v[t]
                last = delta + GAMMA * LAM * (1 - buf_d[t]) * last
                adv[t] = last
            ret = adv + buf_v

        b_o, b_a, b_lp = buf_o.reshape(-1, od), buf_a.reshape(-1), buf_lp.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        mb = T * n // MINIBATCHES
        for _ in range(EPOCHS):  # Clipped PPO update
            perm = torch.randperm(T * n, device=dev)
            for i in range(0, T * n, mb):
                idx = perm[i:i + mb]
                dist = torch.distributions.Categorical(logits=actor(b_o[idx]))
                ratio = (dist.log_prob(b_a[idx]) - b_lp[idx]).exp()
                a_n = (b_adv[idx] - b_adv[idx].mean()) / (b_adv[idx].std() + 1e-8)
                pg = -torch.min(ratio * a_n, ratio.clamp(1 - CLIP, 1 + CLIP) * a_n).mean()
                vf = ((critic(b_o[idx]).squeeze(-1) - b_ret[idx]) ** 2).mean()
                loss = pg + VF * vf - ENT * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
                opt.step()
        torch.cuda.synchronize()
        t_upd += time.perf_counter() - tu


if __name__ == "__main__":
    name, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    solved, steps, wall, mean, t_sim, t_pol, t_upd = train(name, n, seed)
    print(f"{name},{n},{seed},{int(solved)},{steps},{wall:.2f},{mean:.1f},{t_sim:.2f},{t_pol:.2f},{t_upd:.2f}", flush=True)
