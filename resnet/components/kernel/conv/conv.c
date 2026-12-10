#include "../prof.h" // 07/12
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "../cpu_common/conv_cpu.h" // 09/12
#include "../cpu_common/wstore.h" // 10/12
#include "convworld.h"

#define B 1

void exports_planner_convworld_plan_conv(
    uint32_t c_out, 
    uint32_t c_in, 
    uint32_t h_in, 
    uint32_t w_in, 
    uint32_t kh, 
    uint32_t kw, 
    uint32_t stride, 
    uint32_t padding, 
    uint32_t groups,
    convworld_list_f32_t *weights, 
    convworld_list_f32_t *bias,
    exports_planner_convworld_plan_data_t *img, 
    exports_planner_convworld_plan_data_t *ret) {
    PROF_BEGIN // 07/12

    // 1. Extração dos ponteiros lineares flat gerados pelo wit-bindgen
    float *input_flat  = img->input.ptr;
    float *kernel_flat = weights->ptr;
    float *output_flat = img->output.ptr;
    // bias é opcional: lista vazia (len == 0) significa "sem bias", igual ao
    // comportamento de muitas convs do ResNet (bias absorvido pelo BN seguinte).
    float *bias_flat = bias->len > 0 ? bias->ptr : NULL;

    // 09/12: convolução em cpu_common/conv_cpu.h (GEMM em blocos + SIMD, fonte única).
    conv_cpu(input_flat, kernel_flat, bias_flat, NULL, NULL, 0, output_flat,
             (int)c_out, (int)c_in, (int)h_in, (int)w_in, (int)kh, (int)kw,
             (int)stride, (int)padding, groups == 0 ? 1 : (int)groups);

    *ret = *img;

    // --- 30/10: libera os argumentos recebidos (fix de vazamento de memória) ---
    // No ABI de componentes, a função exportada é DONA dos argumentos: o
    // adapter gerado pelo wit-bindgen não os libera, e o post-return só libera
    // o valor de RETORNO. Sem isso, cada chamada vazava os buffers de entrada
    // na memória linear do kernel até estourar os 4 GiB do wasm32
    // (cabi_realloc -> abort). Não liberado aqui: *ret = *img: o record inteiro vai no retorno.
    convworld_list_f32_free(weights);
    convworld_list_f32_free(bias);
    PROF_END(ret); // 07/12
}

// 10/12: pesos uma vez só (cpu_common/wstore.h).
void exports_planner_convworld_plan_load_weights(convworld_string_t *weight_id,
    convworld_list_f32_t *weights, convworld_list_f32_t *bias) {
    ws_entry *e = ws_put(weight_id->ptr, weight_id->len);
    e->w = weights->ptr;                                  // fica com a lista (sem cópia)
    if (bias->len > 0) e->bias = bias->ptr; else free(bias->ptr);
    convworld_string_free(weight_id);
}

// 10/12: conv com os pesos guardados. Cria a saída (img->output pode vir vazio)
// e devolve a entrada VAZIA (o grupo só usa a saída).
void exports_planner_convworld_plan_conv_w(convworld_string_t *weight_id,
    uint32_t c_out, uint32_t c_in, uint32_t h_in, uint32_t w_in, uint32_t kh, uint32_t kw,
    uint32_t stride, uint32_t padding, uint32_t groups,
    exports_planner_convworld_plan_data_t *img, exports_planner_convworld_plan_data_t *ret) {
    PROF_BEGIN
    ws_entry *e = ws_get_or_die(weight_id->ptr, weight_id->len, "conv");
    if (groups == 0) groups = 1;
    size_t oh = (h_in + 2 * padding - kh) / stride + 1, ow = (w_in + 2 * padding - kw) / stride + 1;
    size_t n_out = (size_t)c_out * oh * ow;
    float *out = img->output.len >= n_out ? img->output.ptr : NULL;
    if (!out) {
        free(img->output.ptr);
        out = (float *)malloc(n_out * sizeof(float));
    }
    conv_cpu(img->input.ptr, e->w, e->bias, e->a, e->b, 0, out,
             (int)c_out, (int)c_in, (int)h_in, (int)w_in, (int)kh, (int)kw,
             (int)stride, (int)padding, (int)groups);
    *ret = *img;
    free(img->input.ptr);
    ret->input.ptr = NULL;
    ret->input.len = 0;
    ret->output.ptr = out;
    ret->output.len = n_out;
    convworld_string_free(weight_id);
    PROF_END(ret);
}
