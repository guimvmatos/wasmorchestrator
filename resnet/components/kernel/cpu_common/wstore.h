// ===== cpu_common/wstore.h (10/12) ==========================================
// Pesos guardados por weight-id nos kernels de conv de CPU (como as variantes
// GPU desde 09/11): load-weights guarda uma vez, a conv-w só recebe a entrada.
// Sem isso, os pesos de cada camada atravessavam a fronteira do componente em
// TODA inferência (R18: 45 MB; VGG: > 500 MB).
// Tabela simples (busca linear: dezenas de camadas por grupo). Os ponteiros
// guardados são as próprias listas recebidas (sem cópia); a função exportada é
// dona dos argumentos, então só não as liberamos.
#ifndef WSTORE_H
#define WSTORE_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

typedef struct {
    uint8_t *id;
    size_t id_len;
    float *w;      // pesos [c_out][c_in/g][kh][kw]
    float *bias;   // NULL = sem bias
    float *a, *b;  // BN pronto: v*a + b (NULL = sem BN)
} ws_entry;

static ws_entry *ws_tab = NULL;
static size_t ws_n = 0, ws_cap = 0;

static ws_entry *ws_find(const uint8_t *id, size_t len) {
    for (size_t i = 0; i < ws_n; i++)
        if (ws_tab[i].id_len == len && memcmp(ws_tab[i].id, id, len) == 0) return &ws_tab[i];
    return NULL;
}

// Cria ou reaproveita a entrada (liberando o que havia nela).
static ws_entry *ws_put(const uint8_t *id, size_t len) {
    ws_entry *e = ws_find(id, len);
    if (e) {
        free(e->w); free(e->bias); free(e->a); free(e->b);
        e->w = e->bias = e->a = e->b = NULL;
        return e;
    }
    if (ws_n == ws_cap) {
        ws_cap = ws_cap ? ws_cap * 2 : 64;
        ws_tab = (ws_entry *)realloc(ws_tab, ws_cap * sizeof(ws_entry));
    }
    e = &ws_tab[ws_n++];
    e->id = (uint8_t *)malloc(len ? len : 1);
    memcpy(e->id, id, len);
    e->id_len = len;
    e->w = e->bias = e->a = e->b = NULL;
    return e;
}

// a = scale/sqrt(var+eps), b = beta - mean*a (mesma conta do kernel bn).
// Listas vazias = sem BN (a/b ficam NULL). Libera scale/beta/mean/var.
static void ws_bn(ws_entry *e, float eps, float *scale, size_t n, float *beta, float *mean, float *var) {
    if (n > 0) {
        e->a = (float *)malloc(n * sizeof(float));
        e->b = (float *)malloc(n * sizeof(float));
        for (size_t c = 0; c < n; c++) {
            float a = scale[c] / sqrtf(var[c] + eps);
            e->a[c] = a;
            e->b[c] = beta[c] - mean[c] * a;
        }
    }
    free(scale); free(beta); free(mean); free(var);
}

static ws_entry *ws_get_or_die(const uint8_t *id, size_t len, const char *k) {
    ws_entry *e = ws_find(id, len);
    if (!e) {
        fprintf(stderr, "[%s] weight-id sem load-weights: %.*s\n", k, (int)len, (const char *)id);
        abort();
    }
    return e;
}
#endif
