// ===== cpu_common/gemm_cpu.h (09/12) =========================================
// Gemm (camada densa, y = W x + b) e MatMul em lote da CPU, com vetores de 4
// floats (mesmas extensões de vetor do conv_cpu.h: SIMD do WebAssembly com
// -msimd128; SSE/NEON nativo). Sem threads.
//   gemv_cpu:   4 linhas de W por vez, 2 vetores acumuladores por linha; x é
//               lido uma vez a cada 4 linhas. Limitado pela banda de memória
//               (os pesos da FC do VGG têm 400 MB).
//   matmul_cpu: ordem m-k-n: out[m][n..n+7] += a[m][k] * b[k][n..n+7] (b lido em
//               linha, contíguo; antes o laço interno andava em coluna).
#ifndef GEMM_CPU_H
#define GEMM_CPU_H
#include <stddef.h>
#include <string.h>

typedef float gc_v4 __attribute__((vector_size(16)));
typedef float gc_v4u __attribute__((vector_size(16), aligned(4)));
#define GC_LD(p) (*(const gc_v4u *)(p))
#define GC_ST(p, v) (*(gc_v4u *)(p) = (v))

static inline float gc_hsum(gc_v4 v) { return v[0] + v[1] + v[2] + v[3]; }

// y[i] = b[i] + sum_j W[i*nin + j] * x[j]   (b pode ser NULL)
static void gemv_cpu(const float *W, const float *x, const float *b, float *y, size_t nin, size_t nout) {
    size_t i = 0;
    const size_t j8 = nin & ~(size_t)7;
    for (; i + 4 <= nout; i += 4) {
        const float *w0 = W + i * nin, *w1 = w0 + nin, *w2 = w1 + nin, *w3 = w2 + nin;
        gc_v4 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
        size_t j = 0;
        for (; j < j8; j += 8) {
            gc_v4 x0 = GC_LD(x + j), x1 = GC_LD(x + j + 4);
            a0 += GC_LD(w0 + j) * x0; c0 += GC_LD(w0 + j + 4) * x1;
            a1 += GC_LD(w1 + j) * x0; c1 += GC_LD(w1 + j + 4) * x1;
            a2 += GC_LD(w2 + j) * x0; c2 += GC_LD(w2 + j + 4) * x1;
            a3 += GC_LD(w3 + j) * x0; c3 += GC_LD(w3 + j + 4) * x1;
        }
        float s0 = gc_hsum(a0 + c0), s1 = gc_hsum(a1 + c1), s2 = gc_hsum(a2 + c2), s3 = gc_hsum(a3 + c3);
        for (; j < nin; j++) { s0 += w0[j] * x[j]; s1 += w1[j] * x[j]; s2 += w2[j] * x[j]; s3 += w3[j] * x[j]; }
        y[i] = s0 + (b ? b[i] : 0.0f); y[i + 1] = s1 + (b ? b[i + 1] : 0.0f);
        y[i + 2] = s2 + (b ? b[i + 2] : 0.0f); y[i + 3] = s3 + (b ? b[i + 3] : 0.0f);
    }
    for (; i < nout; i++) {
        const float *w0 = W + i * nin;
        gc_v4 a0 = {0}, c0 = {0};
        size_t j = 0;
        for (; j < j8; j += 8) { a0 += GC_LD(w0 + j) * GC_LD(x + j); c0 += GC_LD(w0 + j + 4) * GC_LD(x + j + 4); }
        float s0 = gc_hsum(a0 + c0);
        for (; j < nin; j++) s0 += w0[j] * x[j];
        y[i] = s0 + (b ? b[i] : 0.0f);
    }
}

// out[M][N] = a[M][K] x b[K][N] (matrizes contíguas, linha a linha)
static void matmul_cpu(const float *a, const float *b, float *out, size_t M, size_t K, size_t N) {
    const size_t n8 = N & ~(size_t)7;
    for (size_t m = 0; m < M; m++) {
        float *o = out + m * N;
        const float *am = a + m * K;
        size_t n = 0;
        for (; n < n8; n += 8) {
            gc_v4 s0 = {0}, s1 = {0};
            for (size_t k = 0; k < K; k++) {
                float av = am[k];
                const float *bk = b + k * N + n;
                s0 += GC_LD(bk) * av; s1 += GC_LD(bk + 4) * av;
            }
            GC_ST(o + n, s0); GC_ST(o + n + 4, s1);
        }
        for (; n < N; n++) {
            float s = 0.0f;
            for (size_t k = 0; k < K; k++) s += am[k] * b[k * N + n];
            o[n] = s;
        }
    }
}
#endif
