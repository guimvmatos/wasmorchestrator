#include "../prof.h" // 07/12
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include "../cpu_common/gemm_cpu.h" // 09/12
#include "../cpu_common/wstore.h"   // 13/12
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

    // Y[i] = dot(A, B_row[i]) + C[i] — 09/12: vetorizado (cpu_common/gemm_cpu.h)
    gemv_cpu(w_ptr, input_ptr, bias->len > 0 ? b_ptr : NULL, out_buf, in_features, out_features);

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

// ===== 13/12: pesos uma vez só (weight-id) ======================================
void exports_planner_gemmworld_plan_load_weights(gemmworld_string_t *weight_id, gemmworld_list_f32_t *weights, gemmworld_list_f32_t *bias) {
    ws_entry *e = ws_put(weight_id->ptr, weight_id->len);
    e->w = weights->ptr;
    if (bias->len > 0) e->bias = bias->ptr; else free(bias->ptr);
    gemmworld_string_free(weight_id);
}

void exports_planner_gemmworld_plan_gemm_w(gemmworld_string_t *weight_id, uint32_t in_features, uint32_t out_features,
    exports_planner_gemmworld_plan_data_t *img, exports_planner_gemmworld_plan_data_t *ret) {
    PROF_BEGIN
    ws_entry *e = ws_get_or_die(weight_id->ptr, weight_id->len, "gemm");
    float *out = (float *)malloc((size_t)out_features * sizeof(float));
    gemv_cpu(e->w, img->input.ptr, e->bias, out, in_features, out_features);
    *ret = *img;
    free(img->input.ptr);
    ret->input.ptr = NULL;
    ret->input.len = 0;
    free(img->output.ptr);
    ret->output.ptr = out;
    ret->output.len = out_features;
    gemmworld_string_free(weight_id);
    PROF_END(ret);
}
