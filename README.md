# CudaGymGL
**Running thousands of training simulations in parallel, on a GPU.**

<p align="center"><img src="assets/cartpole_grid.gif" width="600" alt="Grid of 24 CartPole simulations running at once"></p>
<p align="center"><sub>Many parallel instances of one simulation running side by side.</sub></p>

## 1. Background: how AI learns by trial and error
In **reinforcement learning (RL)**, an AI "agent" learns a task by trying actions in a simulation and getting a score back. Example: balance a pole on a moving cart (**CartPole**, shown above).

<p align="center"><img src="assets/rl_loop.svg" width="560" alt="Agent sends an action to the simulation, which sends back what happened and a score"></p>

The agent needs **millions** of these tries to learn. So the speed of the simulation matters a lot.

## 2. The problem: data keeps crossing between CPU and GPU
The AI model usually trains on the **GPU**, but popular RL simulations (like the ones in the **Gymnasium** library) run on the **CPU**. So every step, data must be copied back and forth: simulation results go to the GPU, and the model's actions come back to the CPU. This happens millions of times per training run and is widely seen as a major overhead. This project tests how much it really matters.

<p align="center"><img src="assets/cpu_gpu_today.svg" width="640" alt="Today: simulation on the CPU and training on the GPU, with data copied between them every step"></p>

## 3. Our approach: put the simulation on the GPU too
<p align="center"><img src="assets/gpu_only.svg" width="640" alt="Goal: simulation and training both on the GPU, no copying between chips"></p>

- **Write the sim in CUDA:** Now both simulation and training run on the GPU.
- **Run thousands of instances in parallel:** Each GPU thread runs one instance of the simulation.
- **Retain modularity:** Wrap the code similar to a normal Gymnasium environment.
- **Visualize the environment:** An OpenGL window renders the sim in real time (like the GIF above).

Simulations: CartPole, Acrobot (a swinging two-link arm) and MountainCar (a car rocking out of a valley), all from Gymnasium.

## 4. Expected results
- **Speed:** steps per second as the number of parallel instances grows from 1 to 100,000. Compare the normal CPU version against our all-GPU version. We expect the GPU to pull far ahead **ONLY** at large counts. This is because these Gymnasium toy environments are actually very simple for the CPU to produce millions of parallel instances. Herein, GPU parallelization should not truly accelerate learning much.
- **Copying cost:** measure how much time CPU-to-GPU copying takes per step, and how much we save by removing it.
- **Demo:** a live window showing many simulations at once.

## 5. Results
Full write-up: [`report/report.pdf`](report/report.pdf). Measured on an RTX 5060 Laptop GPU and a 16-thread Ryzen 9 270:
- **Fast on the GPU alone:** up to 15 billion MountainCar and 6.7 billion CartPole steps/s; at 100,000 parallel instances, 117-353x serial C and 14-40x OpenMP.
- **Copies dominate:** through our Gymnasium wrapper, copying data to and from the CPU every step takes 92-99% of step time, so the GPU only pays off when training stays on the GPU too.
- **Wrapper:** our Gymnasium `VectorEnv` still runs 1,600-4,000x faster than Gymnasium's `SyncVectorEnv` at 100,000 parallel instances.
- **Training does not need it:** PPO on all three environments gets at most 1.9-3.0x faster than with 16 parallel instances (ideal: 256x at 4,096) and stops improving past a few hundred. Each PPO iteration takes about 70 ms regardless of the number of instances, 96% of it in the neural network; the simulator takes only 3-4%, so training uses at most 4 million steps/s, which a CPU already supplies.

<p align="center"><img src="assets/throughput.png" width="700" alt="Steps per second vs number of parallel instances"></p>

## 6. Run it
```bash
make                          # libcudagym.so, bench_gpu, bench_cpu (needs nvcc, gcc)
make viewer                   # OpenGL viewer (needs freeglut, e.g. apt install freeglut3-dev)
./viewer 0                    # 0 = CartPole, 1 = Acrobot, 2 = MountainCar
python tests/test_envs.py     # (optional) correctness checks against Gymnasium
bash bench/run_all.sh         # all benchmarks -> results/*.csv
python bench/plot.py          # figures + table for the report
bash rl/sweep.sh              # PPO vs number of parallel instances -> results/rl.csv (~1.5 h)
python rl/plot_rl.py          # training figure for the report
make report                   # report/report.pdf (runs pdflatex twice)
```
Python use: `from cudagym import CudaVecEnv; env = CudaVecEnv("CartPole", 4096)`.

| Path | Contents |
| --- | --- |
| `src/physics.h` | Physics of one environment instance, shared by CPU and GPU code |
| `src/cudagym.cu` | CUDA kernels (one thread per instance) and the C interface |
| `src/bench_gpu.c`, `src/bench_cpu.c` | GPU and CPU (serial/OpenMP) benchmarks |
| `src/viewer.c` | OpenGL/GLUT viewer |
| `cudagym.py` | Gymnasium `VectorEnv` wrapper (ctypes) |
| `rl/ppo.py` | Minimal PyTorch PPO (CleanRL style, normalized observations) used to test how many parallel instances training needs |
| `tests/`, `bench/`, `results/`, `report/` | Tests, benchmark scripts, raw CSVs, write-up |
