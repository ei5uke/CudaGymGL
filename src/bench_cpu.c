/*----------------------------------------------------------------------
bench_cpu.c: CPU baseline, same physics.h. Instances are split into
contiguous blocks, one per OpenMP thread (as in hmd.c); 1 thread = serial.
Usage: ./bench_cpu <env: 0=CartPole 1=Acrobot 2=MountainCar> <nthrd>   (CSV on stdout)
----------------------------------------------------------------------*/
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>
#include "physics.h"

#define MIN_TIME 0.5  // Seconds per measurement

double wtime() {struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9*t.tv_nsec;}

int main(int argc, char **argv) {
  int env = argc > 1 ? atoi(argv[1]) : CARTPOLE;
  int sd = state_dim(env), od = obs_dim(env), na = num_actions(env);
  int nthrd = argc > 2 ? atoi(argv[2]) : 1;  // Number of OpenMP threads
  omp_set_num_threads(nthrd);
  printf("env,N,backend,steps_per_sec\n");
  for (int n=1; n<=100000; n*=10) {
    float *s = (float*)malloc(sizeof(float)*n*sd), *o = (float*)malloc(sizeof(float)*n*od);
    float *r = (float*)malloc(sizeof(float)*n);
    int *t = (int*)malloc(sizeof(int)*n);
    unsigned *seed = (unsigned*)malloc(sizeof(unsigned)*n);
    unsigned char *term = (unsigned char*)malloc(n), *trunc = (unsigned char*)malloc(n);
    for (int i=0; i<n; i++) {seed[i] = seed_init(1, i); env_reset(env, s+sd*i, seed+i); t[i] = 0;}

    long steps = 0; double t0 = wtime(), el;
    do {
      #pragma omp parallel
      {
        int std = omp_get_thread_num();  // My thread ID
        int is = (long)n*std/nthrd, ie = (long)n*(std+1)/nthrd;  // My block of instances
        for (int i=is; i<ie; i++) {
          int a = (int)(rand_uniform(seed+i)*na);
          env_update(env, s+sd*i, t+i, seed+i, a, r+i, term+i, trunc+i);
          env_obs(env, s+sd*i, o+od*i);
        }
      }
      steps++;
    } while ((el = wtime()-t0) < MIN_TIME);
    printf("%d,%d,%s,%.4e\n", env, n, nthrd == 1 ? "cpu_serial" : "cpu_omp", steps*(double)n/el);
    fflush(stdout);
    free(s); free(o); free(r); free(t); free(seed); free(term); free(trunc);
  }
  return 0;
}
