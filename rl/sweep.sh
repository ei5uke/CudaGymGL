#!/bin/bash
# PPO training vs number of parallel instances -> results/rl.csv (run from the repo root)
echo "env,N,seed,solved,env_steps,wall_s,final_return,sim_s,policy_s,update_s" > results/rl.csv
for env in CartPole Acrobot MountainCar; do
  for n in 1 4 16 64 256 1024 4096 16384; do
    for seed in 0 1 2; do
      python rl/ppo.py $env $n $seed >> results/rl.csv
    done
  done
done
