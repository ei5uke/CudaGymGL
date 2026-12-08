# Build: make            (set ARCH for your GPU, e.g. make ARCH=-arch=sm_80 for A100)
NVCC  ?= nvcc
ARCH  ?= -arch=native
CC    ?= gcc
GLUT_DIR ?=  # Optional prefix of a local freeglut install
GLFLAGS = $(if $(GLUT_DIR),-I$(GLUT_DIR)/include -L$(GLUT_DIR)/lib -Xlinker -rpath=$(GLUT_DIR)/lib) -lglut -lGLU -lGL

all: libcudagym.so bench_gpu bench_cpu

libcudagym.so: src/cudagym.cu src/physics.h src/cudagym.h
	$(NVCC) -O3 $(ARCH) -Xcompiler -fPIC -shared -o $@ src/cudagym.cu

bench_gpu: src/bench_gpu.c src/cudagym.cu src/physics.h src/cudagym.h
	$(NVCC) -O3 $(ARCH) -o $@ src/bench_gpu.c src/cudagym.cu

bench_cpu: src/bench_cpu.c src/physics.h
	$(CC) -O3 -fopenmp -o $@ src/bench_cpu.c -lm

viewer: src/viewer.c src/cudagym.cu src/physics.h src/cudagym.h
	$(NVCC) -O3 $(ARCH) -o $@ src/viewer.c src/cudagym.cu $(GLFLAGS)

.PHONY: report

clean:
	rm -f libcudagym.so bench_gpu bench_cpu viewer

# Two passes so figure and table references resolve
report: report/report.tex
	cd report && pdflatex -interaction=nonstopmode report.tex > /dev/null && pdflatex -interaction=nonstopmode report.tex > /dev/null && rm -f report.aux report.log report.out
