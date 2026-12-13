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

// 13/12c: exp rápida para a SiLU — DESLIGADA por padrão (-DCC_FAST_EXP liga);
// escalar não ganhou do expf no teste nativo; a versão útil é a vetorial (backlog). (o expf da libc era ~25% do tempo de conv do
// YOLO: 16 milhões de saídas com SiLU por imagem). Redução x = n*ln2 + r com
// |r| <= ln2/2 e polinômio de grau 6 (Cephes expf): erro relativo ~2e-7, o
// mesmo nível do expf. Fora de [-87, 88] satura como o expf.
static inline float cc_exp(float x) {
    if (x > 88.0f) x = 88.0f;
    if (x < -87.0f) x = -87.0f;
    float n = __builtin_floorf(x * 1.44269504088896341f + 0.5f);
    float r = x - n * 0.693359375f;
    r = r - n * -2.12194440e-4f;
    float p = 1.9875691500E-4f;
    p = p * r + 1.3981999507E-3f;
    p = p * r + 8.3334519073E-3f;
    p = p * r + 4.1665795894E-2f;
    p = p * r + 1.6666665459E-1f;
    p = p * r + 5.0000001201E-1f;
    p = p * r * r + r + 1.0f;
    union { int32_t i; float f; } u;
    u.i = ((int32_t)n + 127) << 23;
    return p * u.f;
}

static inline float cc_epi(float s, int c, const float *bias, const float *a, const float *b, int act) {
    float v = s + (bias ? bias[c] : 0.0f);
    if (a) v = v * a[c] + b[c];
    if (act == 1) v = v > 0.0f ? v : 0.0f;
#ifndef CC_FAST_EXP
    else if (act == 2) v = v / (1.0f + expf(-v));
#else
    else if (act == 2) v = v / (1.0f + cc_exp(-v));
#endif
    return v;
}


// ===== 13/12: Winograd F(2x2,3x3) na CPU ======================================
// Para conv 3x3 com stride 1 (qualquer padding): cada bloco de 2x2 saídas sai
// de 16 produtos por canal em vez de 36 (2,25x menos multiplicações no GEMM).
//   U = G g G^T (pesos, 4x4 por co,ci), V = B^T d B (entrada, 4x4 por ci,bloco),
//   M[e] = U[e] x V[e] (16 GEMMs co x ci x blocos, mesmo micronúcleo 4x8),
//   Y = A^T m A (2x2 por co,bloco) + epílogo (bias, BN, ativação).
// Blocos de saída processados em faixas de CC_WT blocos (dados na cache).
// Desligar: compilar com -DCC_NO_WINO.
#define CC_WT 64
// 13/12b: U (pesos transformados) guardado por camada: os pesos ficam no mesmo
// endereço entre chamadas (wstore.h), então a transformação é feita uma vez só.
// Chave: endereço + formas + 4 valores dos pesos (se a memória for reaproveitada
// por outra camada, os valores não batem e U é refeito).
typedef struct { const float *w; int M, cin, groups; float s[4]; float *U; } cc_ucache;
static cc_ucache *cc_uc = NULL; static size_t cc_uc_n = 0, cc_uc_cap = 0;
static float *cc_wino_u(const float *w, int M, int cin, int groups, int *novo) {
    const size_t nw = (size_t)groups * M * cin * 9;
    const float s0 = w[0], s1 = w[nw / 3], s2 = w[(2 * nw) / 3], s3 = w[nw - 1];
    for (size_t i = 0; i < cc_uc_n; i++) {
        cc_ucache *c = &cc_uc[i];
        if (c->w == w && c->M == M && c->cin == cin && c->groups == groups) {
            if (c->s[0] == s0 && c->s[1] == s1 && c->s[2] == s2 && c->s[3] == s3) { *novo = 0; return c->U; }
            c->s[0] = s0; c->s[1] = s1; c->s[2] = s2; c->s[3] = s3; *novo = 1; return c->U;
        }
    }
    if (cc_uc_n == cc_uc_cap) {
        cc_uc_cap = cc_uc_cap ? cc_uc_cap * 2 : 64;
        cc_uc = (cc_ucache *)realloc(cc_uc, cc_uc_cap * sizeof(cc_ucache));
    }
    cc_ucache *c = &cc_uc[cc_uc_n++];
    c->w = w; c->M = M; c->cin = cin; c->groups = groups;
    c->s[0] = s0; c->s[1] = s1; c->s[2] = s2; c->s[3] = s3;
    c->U = (float *)malloc((size_t)groups * 16 * M * cin * sizeof(float));
    *novo = 1;
    return c->U;
}
static float *cc_wv = NULL; static size_t cc_wv_cap = 0;
static float *cc_wm = NULL; static size_t cc_wm_cap = 0;

// C[M][ldc] = A[M][K] x B[K][ldb] (só as primeiras nbp colunas, nbp múltiplo de 8)
static void cc_mm(const float *A, const float *B, int ldb, float *C, int ldc, int M, int K, int nbp) {
    for (int co = 0; co < M; co += 4) {
        const int mr = M - co < 4 ? M - co : 4;
        const float *w0 = A + (size_t)co * K;
        const float *w1 = A + (size_t)(co + (mr > 1 ? 1 : 0)) * K;
        const float *w2 = A + (size_t)(co + (mr > 2 ? 2 : 0)) * K;
        const float *w3 = A + (size_t)(co + (mr > 3 ? 3 : 0)) * K;
        for (int j = 0; j < nbp; j += 8) {
            cc_v4 a00 = {0}, a01 = {0}, a10 = {0}, a11 = {0}, a20 = {0}, a21 = {0}, a30 = {0}, a31 = {0};
            const float *pk = B + j;
            for (int k = 0; k < K; k++, pk += ldb) {
                cc_v4 x0 = CC_LD(pk), x1 = CC_LD(pk + 4);
                float s0 = w0[k], s1 = w1[k], s2 = w2[k], s3 = w3[k];
                a00 += x0 * s0; a01 += x1 * s0;
                a10 += x0 * s1; a11 += x1 * s1;
                a20 += x0 * s2; a21 += x1 * s2;
                a30 += x0 * s3; a31 += x1 * s3;
            }
            float *c = C + (size_t)co * ldc + j;
            memcpy(c, &a00, 16); memcpy(c + 4, &a01, 16);
            if (mr > 1) { memcpy(c + ldc, &a10, 16); memcpy(c + ldc + 4, &a11, 16); }
            if (mr > 2) { memcpy(c + 2 * ldc, &a20, 16); memcpy(c + 2 * ldc + 4, &a21, 16); }
            if (mr > 3) { memcpy(c + 3 * ldc, &a30, 16); memcpy(c + 3 * ldc + 4, &a31, 16); }
        }
    }
}

static void conv_wino_cpu(const float *in, const float *w, const float *bias, const float *a, const float *b, int act,
                          float *out, int c_out, int c_in, int h_in, int w_in, int pad, int groups) {
    const int oh = h_in + 2 * pad - 2, ow = w_in + 2 * pad - 2;
    const int th = (oh + 1) / 2, tw = (ow + 1) / 2, T = th * tw;
    const int cin = c_in / groups, M = c_out / groups, HW = h_in * w_in, N = oh * ow;
    int novo = 1;
    float *Uall = cc_wino_u(w, M, cin, groups, &novo);
    float *V = cc_grow(&cc_wv, &cc_wv_cap, (size_t)16 * cin * CC_WT);
    float *Mm = cc_grow(&cc_wm, &cc_wm_cap, (size_t)16 * M * CC_WT);
    for (int g = 0; g < groups; g++) {
        const float *Wg = w + (size_t)g * M * cin * 9;
        const float *Xg = in + (size_t)g * cin * HW;
        float *Og = out + (size_t)g * M * N;
        float *U = Uall + (size_t)g * 16 * M * cin;
        // U[e][co][ci] = G g G^T (só na 1ª chamada da camada)
        if (novo) for (int co = 0; co < M; co++)
            for (int ci = 0; ci < cin; ci++) {
                const float *k = Wg + ((size_t)co * cin + ci) * 9;
                float t[4][3];
                for (int j = 0; j < 3; j++) {
                    float g0 = k[j], g1 = k[3 + j], g2 = k[6 + j];
                    t[0][j] = g0; t[1][j] = 0.5f * (g0 + g1 + g2); t[2][j] = 0.5f * (g0 - g1 + g2); t[3][j] = g2;
                }
                for (int i = 0; i < 4; i++) {
                    float u[4] = { t[i][0], 0.5f * (t[i][0] + t[i][1] + t[i][2]), 0.5f * (t[i][0] - t[i][1] + t[i][2]), t[i][2] };
                    for (int j = 0; j < 4; j++) U[((size_t)(i * 4 + j) * M + co) * cin + ci] = u[j];
                }
            }
        for (int t0 = 0; t0 < T; t0 += CC_WT) {
            const int nt = T - t0 < CC_WT ? T - t0 : CC_WT;
            const int ntp = (nt + 7) & ~7;
            // V[e][ci][t] = B^T d B
            for (int ci = 0; ci < cin; ci++) {
                const float *src = Xg + (size_t)ci * HW;
                for (int t = 0; t < ntp; t++) {
                    float d[4][4];
                    if (t < nt) {
                        const int ty = (t0 + t) / tw, tx = (t0 + t) - ((t0 + t) / tw) * tw;
                        const int y0 = ty * 2 - pad, x0 = tx * 2 - pad;
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < 4; j++) {
                                int iy = y0 + i, ix = x0 + j;
                                d[i][j] = ((unsigned)iy < (unsigned)h_in && (unsigned)ix < (unsigned)w_in) ? src[iy * w_in + ix] : 0.0f;
                            }
                    } else {
                        memset(d, 0, sizeof(d));
                    }
                    float q[4][4];
                    for (int j = 0; j < 4; j++) {
                        q[0][j] = d[0][j] - d[2][j]; q[1][j] = d[1][j] + d[2][j];
                        q[2][j] = d[2][j] - d[1][j]; q[3][j] = d[1][j] - d[3][j];
                    }
                    for (int i = 0; i < 4; i++) {
                        float v0 = q[i][0] - q[i][2], v1 = q[i][1] + q[i][2], v2 = q[i][2] - q[i][1], v3 = q[i][1] - q[i][3];
                        V[((size_t)(i * 4 + 0) * cin + ci) * CC_WT + t] = v0;
                        V[((size_t)(i * 4 + 1) * cin + ci) * CC_WT + t] = v1;
                        V[((size_t)(i * 4 + 2) * cin + ci) * CC_WT + t] = v2;
                        V[((size_t)(i * 4 + 3) * cin + ci) * CC_WT + t] = v3;
                    }
                }
            }
            for (int e = 0; e < 16; e++)
                cc_mm(U + (size_t)e * M * cin, V + (size_t)e * cin * CC_WT, CC_WT, Mm + (size_t)e * M * CC_WT, CC_WT, M, cin, ntp);
            // Y = A^T m A + epílogo
            for (int co = 0; co < M; co++) {
                const int c = g * M + co;
                float *O = Og + (size_t)co * N;
                for (int t = 0; t < nt; t++) {
                    float m[4][4];
                    for (int e = 0; e < 16; e++) m[e / 4][e % 4] = Mm[((size_t)e * M + co) * CC_WT + t];
                    float r0[4], r1[4];
                    for (int j = 0; j < 4; j++) { r0[j] = m[0][j] + m[1][j] + m[2][j]; r1[j] = m[1][j] - m[2][j] - m[3][j]; }
                    float y00 = r0[0] + r0[1] + r0[2], y01 = r0[1] - r0[2] - r0[3];
                    float y10 = r1[0] + r1[1] + r1[2], y11 = r1[1] - r1[2] - r1[3];
                    const int ty = (t0 + t) / tw, tx = (t0 + t) - ((t0 + t) / tw) * tw;
                    const int oy = ty * 2, ox = tx * 2;
                    O[oy * ow + ox] = cc_epi(y00, c, bias, a, b, act);
                    if (ox + 1 < ow) O[oy * ow + ox + 1] = cc_epi(y01, c, bias, a, b, act);
                    if (oy + 1 < oh) {
                        O[(oy + 1) * ow + ox] = cc_epi(y10, c, bias, a, b, act);
                        if (ox + 1 < ow) O[(oy + 1) * ow + ox + 1] = cc_epi(y11, c, bias, a, b, act);
                    }
                }
            }
        }
    }
}

// ===== 13/12c: conv depthwise direta (1 canal de entrada por grupo, 1 de saída) ==
// O GEMM implícito acima trata cada canal como uma "camada" de 1x9: monta o painel
// e roda o micronúcleo de 4 canais com 3 linhas vazias -> ~60x mais lento que as
// outras convs (medido no YOLO, 13/12). Aqui: cada canal vira um plano com a borda
// de zeros já posta, e cada linha de saída é feita em vetores de 4 pixels.
static float *cc_dwp = NULL; static size_t cc_dwp_cap = 0;
static void conv_dw_cpu(const float *in, const float *w, const float *bias, const float *a, const float *b, int act,
                        float *out, int ch, int h_in, int w_in, int kh, int kw, int stride, int pad) {
    const int oh = (h_in + 2 * pad - kh) / stride + 1;
    const int ow = (w_in + 2 * pad - kw) / stride + 1;
    const int hp = h_in + 2 * pad, wp = w_in + 2 * pad + 4; // +4: folga p/ ler 4 além
    float *pl = cc_grow(&cc_dwp, &cc_dwp_cap, (size_t)hp * wp);
    for (int c = 0; c < ch; c++) {
        const float *src = in + (size_t)c * h_in * w_in;
        if (c == 0) memset(pl, 0, (size_t)hp * wp * sizeof(float)); // a borda fica zero; o miolo é regravado
        for (int y = 0; y < h_in; y++) memcpy(pl + (size_t)(y + pad) * wp + pad, src + (size_t)y * w_in, w_in * sizeof(float));
        const float *wc = w + (size_t)c * kh * kw;
        float *oc = out + (size_t)c * oh * ow;
        for (int oy = 0; oy < oh; oy++) {
            const float *r0 = pl + (size_t)(oy * stride) * wp;
            float *o = oc + (size_t)oy * ow;
            int ox = 0;
            if (stride == 1 && kh == 3 && kw == 3) {
                const float *ra = r0, *rb = r0 + wp, *rc = r0 + 2 * wp;
                const float k0 = wc[0], k1 = wc[1], k2 = wc[2], k3 = wc[3], k4 = wc[4], k5 = wc[5], k6 = wc[6], k7 = wc[7], k8 = wc[8];
                for (; ox + 8 <= ow; ox += 8) {
                    cc_v4 p = CC_LD(ra + ox) * k0 + CC_LD(ra + ox + 1) * k1 + CC_LD(ra + ox + 2) * k2
                            + CC_LD(rb + ox) * k3 + CC_LD(rb + ox + 1) * k4 + CC_LD(rb + ox + 2) * k5
                            + CC_LD(rc + ox) * k6 + CC_LD(rc + ox + 1) * k7 + CC_LD(rc + ox + 2) * k8;
                    cc_v4 q = CC_LD(ra + ox + 4) * k0 + CC_LD(ra + ox + 5) * k1 + CC_LD(ra + ox + 6) * k2
                            + CC_LD(rb + ox + 4) * k3 + CC_LD(rb + ox + 5) * k4 + CC_LD(rb + ox + 6) * k5
                            + CC_LD(rc + ox + 4) * k6 + CC_LD(rc + ox + 5) * k7 + CC_LD(rc + ox + 6) * k8;
                    float t[8];
                    memcpy(t, &p, 16); memcpy(t + 4, &q, 16);
                    for (int z = 0; z < 8; z++) o[ox + z] = cc_epi(t[z], c, bias, a, b, act);
                }
            }
            if (stride == 1) {
                for (; ox + 4 <= ow; ox += 4) {
                    cc_v4 acc = {0};
                    for (int i = 0; i < kh; i++) {
                        const float *r = r0 + (size_t)i * wp + ox;
                        for (int j = 0; j < kw; j++) acc += CC_LD(r + j) * wc[i * kw + j];
                    }
                    float t[4];
                    memcpy(t, &acc, 16);
                    for (int q = 0; q < 4; q++) o[ox + q] = cc_epi(t[q], c, bias, a, b, act);
                }
            }
            for (; ox < ow; ox++) {
                float s = 0.0f;
                for (int i = 0; i < kh; i++) {
                    const float *r = r0 + (size_t)i * wp + ox * stride;
                    for (int j = 0; j < kw; j++) s += r[j] * wc[i * kw + j];
                }
                o[ox] = cc_epi(s, c, bias, a, b, act);
            }
        }
    }
}

// ===== 13/12d: SiLU vetorial ==================================================
// A SiLU (x / (1 + e^-x)) chamava o expf da libc uma vez por saída (16 milhões
// por imagem no YOLO). Agora a conv roda com o epílogo sem ativação e a SiLU é
// aplicada depois sobre a saída inteira, 4 valores por vez: exp por redução
// x = n*ln2 + r e polinômio de grau 6 (Cephes expf), erro relativo ~1e-7.
// Desligar: -DCC_NO_VSILU (volta ao expf por saída).
typedef int32_t cc_i4 __attribute__((vector_size(16)));
static inline cc_v4 cc_sel(cc_i4 m, cc_v4 a, cc_v4 b) { // m ? a : b, por pista
    cc_i4 ia, ib;
    memcpy(&ia, &a, 16); memcpy(&ib, &b, 16);
    cc_i4 r = (ia & m) | (ib & ~m);
    cc_v4 o;
    memcpy(&o, &r, 16);
    return o;
}
static inline cc_v4 cc_exp4(cc_v4 x) {
    const cc_v4 hi = {88.0f, 88.0f, 88.0f, 88.0f}, lo = {-87.0f, -87.0f, -87.0f, -87.0f};
    x = cc_sel(x > hi, hi, x);
    x = cc_sel(x < lo, lo, x);
    cc_v4 fx = x * 1.44269504088896341f + 0.5f;
    cc_v4 t = __builtin_convertvector(__builtin_convertvector(fx, cc_i4), cc_v4); // trunca
    cc_v4 n = cc_sel(fx < t, t - 1.0f, t);                                              // floor
    cc_v4 r = x - n * 0.693359375f;
    r = r - n * -2.12194440e-4f;
    cc_v4 p = r * 1.9875691500E-4f + 1.3981999507E-3f;
    p = p * r + 8.3334519073E-3f;
    p = p * r + 4.1665795894E-2f;
    p = p * r + 1.6666665459E-1f;
    p = p * r + 5.0000001201E-1f;
    p = p * r * r + r + 1.0f;
    cc_i4 e = (__builtin_convertvector(n, cc_i4) + 127) << 23;
    cc_v4 sc;
    memcpy(&sc, &e, 16);
    return p * sc;
}
static void cc_silu_vec(float *o, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        cc_v4 v = CC_LD(o + i);
        v = v / (cc_exp4(-v) + 1.0f);
        memcpy(o + i, &v, 16);
    }
    for (; i < n; i++) o[i] = o[i] / (1.0f + expf(-o[i]));
}

// a/b NULL = sem BN (só bias). bias NULL = sem bias.
static void conv_cpu_in(const float *in, const float *w, const float *bias, const float *a, const float *b, int act,
                     float *out, int c_out, int c_in, int h_in, int w_in, int kh, int kw,
                     int stride, int pad, int groups) {
    if (groups <= 0) groups = 1;
#ifndef CC_NO_DW
    if (groups > 1 && groups == c_in && groups == c_out) {
        conv_dw_cpu(in, w, bias, a, b, act, out, c_in, h_in, w_in, kh, kw, stride, pad);
        return;
    }
#endif
#ifndef CC_NO_WINO
    // 13/12: Winograd F(2x2,3x3) nas 3x3 com stride 1 que tenham canais e
    // pixels suficientes para compensar as transformações.
    if (kh == 3 && kw == 3 && stride == 1 && c_in / groups >= 8 && c_out / groups >= 8 &&
        (h_in + 2 * pad - 2) * (w_in + 2 * pad - 2) >= 16) {
        conv_wino_cpu(in, w, bias, a, b, act, out, c_out, c_in, h_in, w_in, pad, groups);
        return;
    }
#endif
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
static void conv_cpu(const float *in, const float *w, const float *bias, const float *a, const float *b, int act,
                     float *out, int c_out, int c_in, int h_in, int w_in, int kh, int kw,
                     int stride, int pad, int groups) {
#ifndef CC_NO_VSILU
    if (act == 2) {
        conv_cpu_in(in, w, bias, a, b, 0, out, c_out, c_in, h_in, w_in, kh, kw, stride, pad, groups);
        const int oh = (h_in + 2 * pad - kh) / stride + 1, ow = (w_in + 2 * pad - kw) / stride + 1;
        cc_silu_vec(out, (size_t)c_out * oh * ow);
        return;
    }
#endif
    conv_cpu_in(in, w, bias, a, b, act, out, c_out, c_in, h_in, w_in, kh, kw, stride, pad, groups);
}
#endif
