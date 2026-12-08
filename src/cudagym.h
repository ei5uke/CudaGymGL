/* cudagym.h: C interface to the batched GPU environments (one global batch per process) */
#ifndef CUDAGYM_H
#define CUDAGYM_H
#ifdef __cplusplus
extern "C" {
#endif
void cg_make(int env, int n, unsigned seed);  // Allocate n parallel instances of env on the GPU and reset them
void cg_reset(unsigned seed, float *obs);     // Reset all instances; obs (host, n*obs_dim) may be NULL
void cg_step(const int *act, float *obs, float *rew,
             unsigned char *term, unsigned char *trunc);  // Host arrays: copy actions in, step, copy results out
void cg_run_random(int nstep);                // nstep steps with random actions drawn on the GPU (no host copies)
void cg_set_state(const float *s);            // Load n*state_dim floats as new episodes (used by tests)
void cg_free(void);
int cg_obs_dim(int env);
int cg_num_actions(int env);
#ifdef __cplusplus
}
#endif
#endif
