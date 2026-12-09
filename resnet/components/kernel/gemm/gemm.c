#include "../prof.h" // 07/12
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include "gemmworld.h"

void exports_planner_gemmworld_plan_gemm(uint32_t in_features, uint32_t out_features, gemmworld_list_f32_t *weights, gemmworld_list_f32_t *bias, exports_planner_gemmworld_plan_data_t *result_container, exports_planner_gemmworld_plan_data_t *ret) {
    PROF_BEGIN // 07/12


    float *out_buf = (float *)malloc(out_features * sizeof(float));
    if (!out_buf) {
        ret->output.ptr = NULL;
        ret->output.len = 0;
        { PROF_END(ret); return; }
    }

    const float *input_ptr = result_container->input.ptr;
    const float *w_ptr = weights->ptr;
    const float *b_ptr = bias->ptr;

    // Y[i] = dot(A, B_row[i]) + C[i]
    for (uint32_t i = 0; i < out_features; ++i) {
        float sum = b_ptr[i];
        uint32_t w_offset = i * in_features;

        for (uint32_t j = 0; j < in_features; ++j) {
            sum += input_ptr[j] * w_ptr[w_offset + j];
        }

        out_buf[i] = sum;
    }

    ret->input.ptr = result_container->input.ptr;
    ret->input.len = result_container->input.len;

    ret->output.ptr = out_buf;
    ret->output.len = out_features;

    ret->reply_to = result_container->reply_to;
    ret->kernels = result_container->kernels;
    ret->current_kernel = result_container->current_kernel;
    ret->request = result_container->request;
    ret->from_step = result_container->from_step;
    ret->model_id = result_container->model_id;

    // --- 30/10: libera os argumentos recebidos (fix de vazamento de memória) ---
    // No ABI de componentes, a função exportada é DONA dos argumentos: o
    // adapter gerado pelo wit-bindgen não os libera, e o post-return só libera
    // o valor de RETORNO. Sem isso, cada chamada vazava os buffers de entrada
    // na memória linear do kernel até estourar os 4 GiB do wasm32
    // (cabi_realloc -> abort). Não liberado aqui: result_container->input vira ret->input; kernels e reply_to vão no retorno.
    gemmworld_list_f32_free(weights);
    gemmworld_list_f32_free(bias);
    gemmworld_list_f32_free(&result_container->output);
    PROF_END(ret); // 07/12
}
