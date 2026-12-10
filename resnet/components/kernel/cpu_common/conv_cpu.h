// ===== cpu_common/conv_cpu.h (09/12) =========================================
// Convolução de CPU, fonte ÚNICA para conv (1), convbn (23), convbnrelu (24) e
// convbnsilu (25): os 4 kernels C só montam a/b por canal e escolhem a ativação.
//
// GEMM implícito por grupo: out[co][p] = sum_k W[co][k] * X[k][p], com
// K = (c_in/grupos)*kh*kw e p = pixel de saída. Para cada faixa de NB pixels:
//   1. monta o painel X[k][0..NB) (im2col só desta faixa, com a borda/padding
//      resolvida UMA vez aqui, não a cada multiplicação); na conv 1x1 com
//      stride 1 e sem padding o painel é a própria entrada (sem cópia);
//   2. micro-núcleo 4 canais x 8 pixels em vetores de 4 floats: 8 acumuladores,
//      cada k = 2 leituras do painel + 4 pesos -> 32 multiplica-somas;
//   3. epílogo: v = (soma + bias[c]) * a[c] + b[c]; ativação 0 nada, 1 relu, 2 silu.
// O painel (até ~1 MB) fica na cache e é reaproveitado por todos os canais.
//
// Vetores com as extensões de vetor do clang (vector_size): com -msimd128 viram
// SIMD do WebAssembly (o wasmtime traduz para SSE/AVX em x86 e NEON em ARM);
// compilado nativo (testes) viram SSE/NEON. Sem threads (WASI p2 não tem).
#ifndef CONV_CPU_H
#define CONV_CPU_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef float cc_v4 __attribute__((vector_size(16)));
typedef float cc_v4u __attribute__((vector_size(16), aligned(4)));
#define CC_LD(p) (*(const cc_v4u *)(p))
#define CC_NB_MAX 64

static float *cc_panel = NULL;
static size_t cc_panel_cap = 0;
static int32_t *cc_pix = NULL;   // por pixel da faixa: oy*stride-pad, ox*stride-pad
static size_t cc_pix_cap = 0;

static float *cc_grow(float **buf, size_t *cap, size_t n) {
    if (n > *cap) {
        free(*buf);
        *buf = (float *)malloc(n * sizeof(float));
        *cap = n;
    }
    return *buf;
}

static inline float cc_epi(float s, int c, const float *bias, const float *a, const float *b, int act) {
    float v = s + (bias ? bias[c] : 0.0f);
    if (a) v = v * a[c] + b[c];
    if (act == 1) v = v > 0.0f ? v : 0.0f;
    else if (act == 2) v = v / (1.0f + expf(-v));
    return v;
}

// a/b NULL = sem BN (só bias). bias NULL = sem bias.
static void conv_cpu(const float *in, const float *w, const float *bias, const float *a, const float *b, int act,
                     float *out, int c_out, int c_in, int h_in, int w_in, int kh, int kw,
                     int stride, int pad, int groups) {
    if (groups <= 0) groups = 1;
    const int oh = (h_in + 2 * pad - kh) / stride + 1;
    const int ow = (w_in + 2 * pad - kw) / stride + 1;
    const int N = oh * ow, HW = h_in * w_in, khw = kh * kw;
    const int cin_pg = c_in / groups, M = c_out / groups, K = cin_pg * khw;
    const int NB = K > 2048 ? 32 : CC_NB_MAX;
    const int direct1x1 = (kh == 1 && kw == 1 && stride == 1 && pad == 0);
    float *panel = cc_grow(&cc_panel, &cc_panel_cap, (size_t)K * NB);
    if ((size_t)(2 * NB) > cc_pix_cap) {
        free(cc_pix);
        cc_pix = (int32_t *)malloc(2 * NB * sizeof(int32_t));
        cc_pix_cap = 2 * NB;
    }
    for (int g = 0; g < groups; g++) {
        const float *Wg = w + (size_t)g * M * K;
        const float *Xg = in + (size_t)g * cin_pg * HW;
        float *Og = out + (size_t)g * M * N;
        for (int p0 = 0; p0 < N; p0 += NB) {
            const int nb = N - p0 < NB ? N - p0 : NB;
            const int nbp = (nb + 7) & ~7;
            const float *P;
            int ld;
            if (direct1x1 && nb == NB) {
                P = Xg + p0;
                ld = HW;
            } else {
                for (int j = 0; j < nb; j++) {
                    int pix = p0 + j, oy = pix / ow, ox = pix - oy * ow;
                    cc_pix[2 * j] = oy * stride - pad;
                    cc_pix[2 * j + 1] = ox * stride - pad;
                }
                for (int k = 0; k < K; k++) {
                    int ci = k / khw, r = k - ci * khw, ki = r / kw, kj = r - ki * kw;
                    const float *src = Xg + (size_t)ci * HW;
                    float *dst = panel + (size_t)k * NB;
                    for (int j = 0; j < nb; j++) {
                        int iy = cc_pix[2 * j] + ki, ix = cc_pix[2 * j + 1] + kj;
                        dst[j] = ((unsigned)iy < (unsigned)h_in && (unsigned)ix < (unsigned)w_in) ? src[iy * w_in + ix] : 0.0f;
                    }
                    for (int j = nb; j < nbp; j++) dst[j] = 0.0f;
                }
                P = panel;
                ld = NB;
            }
            for (int co = 0; co < M; co += 4) {
                const int mr = M - co < 4 ? M - co : 4;
                const float *w0 = Wg + (size_t)co * K;
                const float *w1 = Wg + (size_t)(co + (mr > 1 ? 1 : 0)) * K;
                const float *w2 = Wg + (size_t)(co + (mr > 2 ? 2 : 0)) * K;
                const float *w3 = Wg + (size_t)(co + (mr > 3 ? 3 : 0)) * K;
                for (int j = 0; j < nbp; j += 8) {
                    cc_v4 a00 = {0}, a01 = {0}, a10 = {0}, a11 = {0}, a20 = {0}, a21 = {0}, a30 = {0}, a31 = {0};
                    const float *pk = P + j;
                    for (int k = 0; k < K; k++, pk += ld) {
                        cc_v4 x0 = CC_LD(pk), x1 = CC_LD(pk + 4);
                        float s0 = w0[k], s1 = w1[k], s2 = w2[k], s3 = w3[k];
                        a00 += x0 * s0; a01 += x1 * s0;
                        a10 += x0 * s1; a11 += x1 * s1;
                        a20 += x0 * s2; a21 += x1 * s2;
                        a30 += x0 * s3; a31 += x1 * s3;
                    }
                    float acc[4][8];
                    memcpy(acc[0], &a00, 16); memcpy(acc[0] + 4, &a01, 16);
                    memcpy(acc[1], &a10, 16); memcpy(acc[1] + 4, &a11, 16);
                    memcpy(acc[2], &a20, 16); memcpy(acc[2] + 4, &a21, 16);
                    memcpy(acc[3], &a30, 16); memcpy(acc[3] + 4, &a31, 16);
                    const int jn = nb - j < 8 ? nb - j : 8;
                    for (int r = 0; r < mr; r++) {
                        const int c = g * M + co + r;
                        float *o = Og + (size_t)(co + r) * N + p0 + j;
                        for (int jj = 0; jj < jn; jj++) o[jj] = cc_epi(acc[r][jj], c, bias, a, b, act);
                    }
                }
            }
        }
    }
}
#endif
