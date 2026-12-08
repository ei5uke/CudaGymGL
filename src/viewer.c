/*----------------------------------------------------------------------
viewer.c: OpenGL (GLUT) animation of a G x G grid of parallel environment instances.
Physics runs on the GPU (cudagym); each frame the observations are copied
back and drawn. CartPole uses a simple balancing rule with 10% random
pushes; Acrobot uses random actions; MountainCar mostly pushes along its velocity.
Usage: ./viewer [env: 0=CartPole 1=Acrobot 2=MountainCar] [shot.ppm]
       (with shot.ppm: save frame 10 as an image and exit)
----------------------------------------------------------------------*/
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <GL/glut.h>
#include "physics.h"
#include "cudagym.h"

#define G 8          // Grid of G x G instances
#define N (G*G)
#define WIN 800      // Window size in pixels

int env, frame, act[N];
char *shot;
float obs[N*6], rew[N];
unsigned char term[N], trc[N];
unsigned seed = 7;

float uniform(float lo, float hi) {return lo + (hi-lo)*rand_uniform(&seed);}

/* Spread the instances over the state space so they start out looking different */
void random_init() {
  float s[N*4];
  for (int i=0; i<N; i++) {
    float *x = s + state_dim(env)*i;
    if (env == CARTPOLE) {x[0] = uniform(-2, 2); x[1] = uniform(-1, 1); x[2] = uniform(-0.15f, 0.15f); x[3] = uniform(-1, 1);}
    else if (env == ACROBOT) {x[0] = uniform(-PI, PI); x[1] = uniform(-PI, PI); x[2] = uniform(-2, 2); x[3] = uniform(-2, 2);}
    else {x[0] = uniform(-1.2f, 0.5f); x[1] = uniform(-0.03f, 0.03f);}
  }
  cg_set_state(s);
}

void line(float x0, float y0, float x1, float y1) {
  glBegin(GL_LINES); glVertex2f(x0, y0); glVertex2f(x1, y1); glEnd();
}

void disk(float x, float y, float r) {
  glBegin(GL_TRIANGLE_FAN);
  glVertex2f(x, y);
  for (int k=0; k<=12; k++) glVertex2f(x + r*cosf(k*PI/6), y + r*sinf(k*PI/6));
  glEnd();
}

/* Draw instance i in local coordinates [-1,1]^2 */
void draw_instance(const float *o) {
  if (env == CARTPOLE) {
    float x = o[0]/2.4f*0.8f, y = -0.3f, L = 0.8f, th = o[2];
    glColor3f(0.6f, 0.6f, 0.6f); line(-0.9f, y, 0.9f, y);           // Track
    glColor3f(0.16f, 0.47f, 0.84f); glRectf(x-0.15f, y-0.07f, x+0.15f, y+0.07f);  // Cart
    float bad = fminf(fabsf(th)/0.21f, 1.0f);                        // Pole: orange as it nears the limit
    glColor3f(0.2f + 0.7f*bad, 0.2f + 0.2f*bad, 0.2f);
    line(x, y, x + L*sinf(th), y + L*cosf(th));
  }
  else if (env == ACROBOT) {
    float t1 = atan2f(o[1], o[0]), t2 = atan2f(o[3], o[2]), l = 0.45f;
    float x1 = l*sinf(t1), y1 = 0.1f - l*cosf(t1);
    float x2 = x1 + l*sinf(t1+t2), y2 = y1 - l*cosf(t1+t2);
    glColor3f(0.6f, 0.6f, 0.6f); line(-0.9f, 0.1f+l, 0.9f, 0.1f+l);  // Goal height
    glColor3f(0.16f, 0.47f, 0.84f); line(0, 0.1f, x1, y1);
    glColor3f(0.92f, 0.41f, 0.2f); line(x1, y1, x2, y2);
    glColor3f(0.2f, 0.2f, 0.2f); disk(0, 0.1f, 0.04f);
  }
  else {  // Hill y = sin(3x) over x in [-1.2, 0.6], mapped to [-0.9, 0.9]
    float sx = 1.0f, x = -0.9f + sx*(o[0]+1.2f);
    glColor3f(0.6f, 0.6f, 0.6f);
    glBegin(GL_LINE_STRIP);
    for (int k=0; k<=36; k++) {float p = -1.2f + 0.05f*k; glVertex2f(-0.9f + sx*(p+1.2f), 0.4f*sinf(3*p));}
    glEnd();
    glColor3f(0.2f, 0.2f, 0.2f); line(-0.9f + sx*1.7f, 0.4f*sinf(1.5f), -0.9f + sx*1.7f, 0.4f*sinf(1.5f)+0.3f);  // Goal flag
    glColor3f(0.16f, 0.47f, 0.84f); disk(x, 0.4f*sinf(3*o[0]) + 0.07f, 0.07f);  // Car
  }
}

void draw_scene() {
  int od = obs_dim(env);
  glClear(GL_COLOR_BUFFER_BIT);
  for (int i=0; i<N; i++) {
    glPushMatrix();
    glTranslatef(i%G + 0.5f, i/G + 0.5f, 0);
    glScalef(0.45f, 0.45f, 1);
    draw_instance(obs + od*i);
    glPopMatrix();
  }
}

void display() {draw_scene(); glutSwapBuffers();}

void save_ppm(const char *file) {
  static unsigned char px[WIN*WIN*3];
  glReadPixels(0, 0, WIN, WIN, GL_RGB, GL_UNSIGNED_BYTE, px);
  FILE *fp = fopen(file, "wb");
  fprintf(fp, "P6\n%d %d\n255\n", WIN, WIN);
  for (int y=WIN-1; y>=0; y--) fwrite(px + 3*WIN*y, 1, 3*WIN, fp);  // Flip rows
  fclose(fp);
}

void timer(int ms) {
  for (int i=0; i<N; i++) {  // Choose actions on the host
    if (env == CARTPOLE && rand_uniform(&seed) > 0.1f) act[i] = obs[4*i+2] + 0.5f*obs[4*i+3] > 0;
    else if (env == MOUNTAINCAR && rand_uniform(&seed) > 0.3f) act[i] = obs[2*i+1] >= 0 ? 2 : 0;  // Pump energy
    else act[i] = (int)(rand_uniform(&seed)*num_actions(env));
  }
  cg_step(act, obs, rew, term, trc);  // Step all instances on the GPU
  glutPostRedisplay();
  if (shot && ++frame == 10) {draw_scene(); glFinish(); save_ppm(shot); cg_free(); exit(0);}  // Read before the swap
  glutTimerFunc(ms, timer, ms);
}

int main(int argc, char **argv) {
  env = argc > 1 ? atoi(argv[1]) : CARTPOLE;
  shot = argc > 2 ? argv[2] : NULL;
  cg_make(env, N, 1);
  random_init();
  glutInit(&argc, argv);
  glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB);
  glutInitWindowSize(WIN, WIN);
  glutCreateWindow("CudaGymGL");
  glClearColor(1, 1, 1, 1);
  glLineWidth(2);
  glMatrixMode(GL_PROJECTION); glLoadIdentity(); gluOrtho2D(0, G, 0, G);
  glutDisplayFunc(display);
  int ms = env == ACROBOT ? 50 : 20;  // Roughly real time
  glutTimerFunc(ms, timer, ms);
  glutMainLoop();
  return 0;
}
