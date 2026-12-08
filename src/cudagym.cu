/*----------------------------------------------------------------------
cudagym.cu: batched RL environments on a CUDA GPU.
One CUDA thread steps one environment instance (interleaved loop over
instances, as in cal_pi of hypi_setdevice.cu). Physics comes from physics.h.
----------------------------------------------------------------------*/
#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include "physics.h"
#include "cudagym.h"

#define NUM_THREAD 256  // Number of threads per block

__constant__ int DENV;  // Environment type
__constant__ int DN;    // Number of environment instances

static int env, n, nblock;
static float *dev_s, *dev_o, *dev_r;          // State, observation, reward
static int *dev_tstep, *dev_a;                    // Episode step counter, action
static unsigned *dev_seed;                    // Per-instance random seed
static unsigned char *dev_term, *dev_trunc;   // Episode end flags

static void check(const char *where) {
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {fprintf(stderr, "CUDA error in %s: %s\n", where, cudaGetErrorString(e)); exit(1);}
}

/*--------------------------------------------------------------------*/
__global__ void reset_kernel(float *s, int *t, unsigned *seed, float *o, unsigned base, int nthreads, int nblocks) {
  int sd = state_dim(DENV), od = obs_dim(DENV);
  for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<DN; i+=nthreads*nblocks) {
    seed[i] = seed_init(base, i);
    env_reset(DENV, s+sd*i, seed+i);
    t[i] = 0;
    env_obs(DENV, s+sd*i, o+od*i);
  }
}

/* a == NULL: draw random actions on the GPU */
__global__ void step_kernel(float *s, int *t, unsigned *seed, const int *a, float *o,
                            float *r, unsigned char *term, unsigned char *trunc, int nthreads, int nblocks) {
  int sd = state_dim(DENV), od = obs_dim(DENV), na = num_actions(DENV);
  for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<DN; i+=nthreads*nblocks) {
    int act = a ? a[i] : (int)(rand_uniform(seed+i)*na);
    env_update(DENV, s+sd*i, t+i, seed+i, act, r+i, term+i, trunc+i);
    env_obs(DENV, s+sd*i, o+od*i);
  }
}

__global__ void obs_kernel(float *s, float *o, int nthreads, int nblocks) {
  int sd = state_dim(DENV), od = obs_dim(DENV);
  for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<DN; i+=nthreads*nblocks)
    env_obs(DENV, s+sd*i, o+od*i);
}

/*--------------------------------------------------------------------*/
void cg_make(int e, int num, unsigned seed) {
  env = e; n = num;
  nblock = (n+NUM_THREAD-1)/NUM_THREAD;
  cudaMalloc((void**)&dev_s, sizeof(float)*n*state_dim(env));
  cudaMalloc((void**)&dev_o, sizeof(float)*n*obs_dim(env));
  cudaMalloc((void**)&dev_r, sizeof(float)*n);
  cudaMalloc((void**)&dev_tstep, sizeof(int)*n);
  cudaMalloc((void**)&dev_a, sizeof(int)*n);
  cudaMalloc((void**)&dev_seed, sizeof(unsigned)*n);
  cudaMalloc((void**)&dev_term, n);
  cudaMalloc((void**)&dev_trunc, n);
  cudaMemcpyToSymbol(DENV, &env, sizeof(int), 0, cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(DN, &n, sizeof(int), 0, cudaMemcpyHostToDevice);
  check("cg_make");
  cg_reset(seed, NULL);
}

void cg_reset(unsigned seed, float *obs) {
  reset_kernel<<<nblock,NUM_THREAD>>>(dev_s, dev_tstep, dev_seed, dev_o, seed, NUM_THREAD, nblock);
  check("reset_kernel");
  if (obs) cudaMemcpy(obs, dev_o, sizeof(float)*n*obs_dim(env), cudaMemcpyDeviceToHost);
}

void cg_step(const int *act, float *obs, float *rew, unsigned char *term, unsigned char *trunc) {
  cudaMemcpy(dev_a, act, sizeof(int)*n, cudaMemcpyHostToDevice);
  step_kernel<<<nblock,NUM_THREAD>>>(dev_s, dev_tstep, dev_seed, dev_a, dev_o, dev_r, dev_term, dev_trunc, NUM_THREAD, nblock);
  check("step_kernel");
  cudaMemcpy(obs, dev_o, sizeof(float)*n*obs_dim(env), cudaMemcpyDeviceToHost);
  cudaMemcpy(rew, dev_r, sizeof(float)*n, cudaMemcpyDeviceToHost);
  cudaMemcpy(term, dev_term, n, cudaMemcpyDeviceToHost);
  cudaMemcpy(trunc, dev_trunc, n, cudaMemcpyDeviceToHost);
}

void cg_run_random(int nstep) {
  for (int k=0; k<nstep; k++)
    step_kernel<<<nblock,NUM_THREAD>>>(dev_s, dev_tstep, dev_seed, NULL, dev_o, dev_r, dev_term, dev_trunc, NUM_THREAD, nblock);
  float r0;  // Retrieving a result waits for the kernels to finish
  cudaMemcpy(&r0, dev_r, sizeof(float), cudaMemcpyDeviceToHost);
  check("cg_run_random");
}

void cg_set_state(const float *s) {
  cudaMemcpy(dev_s, s, sizeof(float)*n*state_dim(env), cudaMemcpyHostToDevice);
  cudaMemset(dev_tstep, 0, sizeof(int)*n);  // New episodes
  obs_kernel<<<nblock,NUM_THREAD>>>(dev_s, dev_o, NUM_THREAD, nblock);
  check("cg_set_state");
}

void cg_free(void) {
  cudaFree(dev_s); cudaFree(dev_o); cudaFree(dev_r); cudaFree(dev_tstep);
  cudaFree(dev_a); cudaFree(dev_seed); cudaFree(dev_term); cudaFree(dev_trunc);
}

int cg_obs_dim(int e) {return obs_dim(e);}
int cg_num_actions(int e) {return num_actions(e);}
