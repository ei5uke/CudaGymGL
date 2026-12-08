/*----------------------------------------------------------------------
physics.h: physics of ONE environment instance. Shared by the serial/OpenMP
CPU baseline (gcc) and the CUDA kernels (nvcc), so both run identical math.
Each state is a small float array; all functions are pure C.
----------------------------------------------------------------------*/
#ifndef PHYSICS_H
#define PHYSICS_H
#include <math.h>

#ifdef __CUDACC__
#define HD static inline __host__ __device__
#else
#define HD static inline
#endif

enum {CARTPOLE = 0, ACROBOT = 1, MOUNTAINCAR = 2};

#define PI 3.14159265f

// CartPole-v1 constants (same as Gymnasium)
#define CP_G   9.8f
#define CP_MC  1.0f          // Cart mass
#define CP_MP  0.1f          // Pole mass
#define CP_L   0.5f          // Half pole length
#define CP_F   10.0f         // Push force
#define CP_TAU 0.02f         // Time step

// Acrobot-v1 constants (same as Gymnasium, "book" dynamics)
#define AC_DT 0.2f

// MountainCar-v0 constants (same as Gymnasium)
#define MC_FORCE 0.001f
#define MC_GRAV  0.0025f
#define MC_VMAX  0.07f
#define MC_XMIN  -1.2f
#define MC_XMAX  0.6f
#define MC_GOAL  0.5f

HD int state_dim(int env) {return env == MOUNTAINCAR ? 2 : 4;}
HD int obs_dim(int env) {return env == ACROBOT ? 6 : state_dim(env);}
HD int num_actions(int env) {return env == CARTPOLE ? 2 : 3;}
HD int max_steps(int env) {return env == MOUNTAINCAR ? 200 : 500;}  // Gymnasium TimeLimit

/* xorshift32 random number in [0,1); seed must be nonzero */
HD float rand_uniform(unsigned *seed) {
  unsigned x = *seed;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  *seed = x;
  return (x >> 8)*(1.0f/16777216.0f);
}

/*--------------------------------------------------------------------*/
HD void env_reset(int env, float *s, unsigned *seed) {
  if (env == MOUNTAINCAR) {  // Position Uniform(-0.6,-0.4), at rest
    s[0] = -0.6f + 0.2f*rand_uniform(seed); s[1] = 0;
    return;
  }
  float a = env == CARTPOLE ? 0.05f : 0.1f;  // Uniform(-a,a) start, as Gymnasium
  for (int k=0; k<4; k++) s[k] = a*(2*rand_uniform(seed)-1);
}

/*--------------------------------------------------------------------*/
HD int cartpole_step(float *s, int a) {  // s = [x, x_dot, theta, theta_dot]
  float force = a == 1 ? CP_F : -CP_F;
  float c = cosf(s[2]), sn = sinf(s[2]), mt = CP_MC+CP_MP, pml = CP_MP*CP_L;
  float temp = (force + pml*s[3]*s[3]*sn)/mt;
  float thacc = (CP_G*sn - c*temp)/(CP_L*(4.0f/3.0f - CP_MP*c*c/mt));
  float xacc = temp - pml*thacc*c/mt;
  s[0] += CP_TAU*s[1]; s[1] += CP_TAU*xacc;  // Explicit Euler
  s[2] += CP_TAU*s[3]; s[3] += CP_TAU*thacc;
  return s[0] < -2.4f || s[0] > 2.4f || s[2] < -0.20943951f || s[2] > 0.20943951f;
}

/*--------------------------------------------------------------------*/
HD void acrobot_deriv(const float *s, float tq, float *d) {  // Unit masses, lengths, inertias
  float lc = 0.5f, g = 9.8f, c2 = cosf(s[1]), s2 = sinf(s[1]);
  float d1 = lc*lc + (1 + lc*lc + 2*lc*c2) + 2;
  float d2 = lc*lc + lc*c2 + 1;
  float phi2 = lc*g*cosf(s[0]+s[1]-PI/2);
  float phi1 = -lc*s[3]*s[3]*s2 - 2*lc*s[3]*s[2]*s2 + (lc+1)*g*cosf(s[0]-PI/2) + phi2;
  float dd2 = (tq + d2/d1*phi1 - lc*s[2]*s[2]*s2 - phi2)/(lc*lc + 1 - d2*d2/d1);
  d[0] = s[2]; d[1] = s[3]; d[2] = -(d2*dd2 + phi1)/d1; d[3] = dd2;
}

HD float wrap_pi(float x) {while (x > PI) x -= 2*PI; while (x < -PI) x += 2*PI; return x;}
HD float clip(float x, float m) {return x > m ? m : x < -m ? -m : x;}

HD int acrobot_step(float *s, int a) {  // s = [theta1, theta2, dtheta1, dtheta2]
  float k1[4], k2[4], k3[4], k4[4], y[4], tq = a-1.0f, h = AC_DT;
  acrobot_deriv(s, tq, k1);  // One RK4 step
  for (int k=0; k<4; k++) y[k] = s[k] + h/2*k1[k];
  acrobot_deriv(y, tq, k2);
  for (int k=0; k<4; k++) y[k] = s[k] + h/2*k2[k];
  acrobot_deriv(y, tq, k3);
  for (int k=0; k<4; k++) y[k] = s[k] + h*k3[k];
  acrobot_deriv(y, tq, k4);
  for (int k=0; k<4; k++) s[k] += h/6*(k1[k] + 2*k2[k] + 2*k3[k] + k4[k]);
  s[0] = wrap_pi(s[0]); s[1] = wrap_pi(s[1]);
  s[2] = clip(s[2], 4*PI); s[3] = clip(s[3], 9*PI);
  return -cosf(s[0]) - cosf(s[1]+s[0]) > 1.0f;  // Tip above the bar
}

/*--------------------------------------------------------------------*/
HD int mountaincar_step(float *s, int a) {  // s = [position, velocity]
  s[1] = clip(s[1] + (a-1)*MC_FORCE - MC_GRAV*cosf(3*s[0]), MC_VMAX);
  s[0] += s[1];
  if (s[0] < MC_XMIN) s[0] = MC_XMIN;
  if (s[0] > MC_XMAX) s[0] = MC_XMAX;
  if (s[0] == MC_XMIN && s[1] < 0) s[1] = 0;  // Inelastic left wall
  return s[0] >= MC_GOAL && s[1] >= 0;
}

/*--------------------------------------------------------------------*/
HD void env_obs(int env, const float *s, float *o) {
  if (env == ACROBOT) {
    o[0] = cosf(s[0]); o[1] = sinf(s[0]); o[2] = cosf(s[1]); o[3] = sinf(s[1]);
    o[4] = s[2]; o[5] = s[3];
  }
  else for (int k=0; k<state_dim(env); k++) o[k] = s[k];
}

/* One step of one instance: physics, reward, time limit, auto-reset */
HD void env_update(int env, float *s, int *t, unsigned *seed, int a,
                   float *rew, unsigned char *term, unsigned char *trunc) {
  if (env == CARTPOLE) {*term = cartpole_step(s, a); *rew = 1.0f;}
  else if (env == ACROBOT) {*term = acrobot_step(s, a); *rew = *term ? 0.0f : -1.0f;}
  else {*term = mountaincar_step(s, a); *rew = -1.0f;}
  *trunc = ++*t >= max_steps(env);
  if (*term || *trunc) {env_reset(env, s, seed); *t = 0;}
}

/* Distinct nonzero seed per instance */
HD unsigned seed_init(unsigned base, int i) {
  unsigned x = (base*2654435761u) ^ ((unsigned)(i+1)*2246822519u);
  x = x ? x : 1u;
  for (int k=0; k<4; k++) rand_uniform(&x);  // Mix the bits
  return x;
}

#endif
