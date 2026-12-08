/*----------------------------------------------------------------------
bench_gpu.c: environment steps per second on the GPU vs number of parallel instances N.
Random actions are drawn on the GPU, so no data crosses to the host.
Usage: ./bench_gpu <env: 0=CartPole 1=Acrobot 2=MountainCar>   (CSV on stdout)
----------------------------------------------------------------------*/
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "physics.h"
#include "cudagym.h"

#define MIN_TIME 0.5  // Seconds per measurement

double wtime() {struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9*t.tv_nsec;}

int main(int argc, char **argv) {
  int env = argc > 1 ? atoi(argv[1]) : CARTPOLE;
  printf("env,N,backend,steps_per_sec\n");
  for (int n=1; n<=100000; n*=10) {
    cg_make(env, n, 1);
    cg_run_random(10);  // Warm up
    long steps = 0; double t0 = wtime(), t;
    do {cg_run_random(10); steps += 10;} while ((t = wtime()-t0) < MIN_TIME);
    printf("%d,%d,cuda_kernel,%.4e\n", env, n, steps*(double)n/t);
    fflush(stdout);
    cg_free();
  }
  return 0;
}
