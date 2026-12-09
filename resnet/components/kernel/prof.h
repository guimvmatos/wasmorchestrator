// 07/12: tempo de cálculo medido dentro do kernel de CPU.
// PROF_BEGIN no começo da função exportada; PROF_END(ret) antes de cada saída,
// depois de o retorno estar montado. O tempo (u64 LE, ns, relógio monotônico
// do WASI) vai nos 8 bytes do campo `kernels` do record devolvido; o grupo lê
// esse campo (antes não usado no retorno) e subtrai do tempo da chamada para
// separar cálculo de cópia pelo ABI. Custo: duas leituras do relógio.
#ifndef ROAM_PROF_H
#define ROAM_PROF_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t roam_prof_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

#define PROF_BEGIN uint64_t roam_prof_t0 = roam_prof_now_ns();
#define PROF_END(retp) do { \
    uint64_t roam_prof_d = roam_prof_now_ns() - roam_prof_t0; \
    uint8_t *roam_prof_p = (uint8_t *)malloc(8); \
    if (roam_prof_p) { memcpy(roam_prof_p, &roam_prof_d, 8); \
        (retp)->kernels.ptr = roam_prof_p; (retp)->kernels.len = 8; } \
} while (0)
#endif
