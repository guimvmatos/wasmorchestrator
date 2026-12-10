#include "../prof.h" // 07/12
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "../cpu_common/conv_cpu.h" // 09/12
#include "../cpu_common/wstore.h" // 10/12
#include "convbnsiluworld.h"

// 08/12: Conv (+ BatchNormalization opcional) + SiLU fundidos (kernel_type 25).
// Copiado do convbnrelu (24); muda o epílogo: v = (sum + bias) * a + b e
// out = v * sigmoid(v) = v / (1 + exp(-v)). Sem BN (listas scale/beta/mean/var
// vazias: Conv -> Sigmoid -> Mul do YOLO, já exportado com BN dobrado no peso),
// a = 1 e b = 0.

#define B 1

void exports_planner_convbnsiluworld_plan_convbnsilu(
    uint32_t c_out,
    uint32_t c_in,
    uint32_t h_in,
    uint32_t w_in,
    uint32_t kh,
    uint32_t kw,
    uint32_t stride,
    uint32_t padding,
    uint32_t groups,
    float epsilon,
    convbnsiluworld_list_f32_t *weights,
    convbnsiluworld_list_f32_t *bias,
    convbnsiluworld_list_f32_t *scale,
    convbnsiluworld_list_f32_t *beta,
    convbnsiluworld_list_f32_t *mean,
    convbnsiluworld_list_f32_t *var,
    exports_planner_convbnsiluworld_plan_data_t *img,
    exports_planner_convbnsiluworld_plan_data_t *ret) {
    PROF_BEGIN // 07/12

    float *input_flat  = img->input.ptr;
    float *kernel_flat = weights->ptr;
    float *output_flat = img->output.ptr;
    // bias do Conv é opcional (lista vazia = sem bias), igual ao kernel conv.
    float *bias_flat = bias->len > 0 ? bias->ptr : NULL;

    if (groups == 0) groups = 1;

    // Coeficientes do BN por canal de saída (mesma conta do kernel bn).
    float *bn_a = (float *)malloc(sizeof(float) * c_out);
    float *bn_b = (float *)malloc(sizeof(float) * c_out);
    for (uint32_t co = 0; co < c_out; co++) {
        if (scale->len == 0) { bn_a[co] = 1.0f; bn_b[co] = 0.0f; continue; }
        float a = scale->ptr[co] / sqrtf(var->ptr[co] + epsilon);
        bn_a[co] = a;
        bn_b[co] = beta->ptr[co] - mean->ptr[co] * a;
    }

    // 09/12: convolução em cpu_common/conv_cpu.h (GEMM em blocos + SIMD, fonte única).
    conv_cpu(input_flat, kernel_flat, bias_flat, bn_a, bn_b, 2, output_flat,
             (int)c_out, (int)c_in, (int)h_in, (int)w_in, (int)kh, (int)kw,
             (int)stride, (int)padding, (int)groups);
    free(bn_a);
    free(bn_b);

    *ret = *img;

    // A função exportada é dona dos argumentos (ver conv.c, fix de 30/10).
    convbnsiluworld_list_f32_free(weights);
    convbnsiluworld_list_f32_free(bias);
    convbnsiluworld_list_f32_free(scale);
    convbnsiluworld_list_f32_free(beta);
    convbnsiluworld_list_f32_free(mean);
    convbnsiluworld_list_f32_free(var);
    PROF_END(ret); // 07/12
}

// 10/12: pesos uma vez só (cpu_common/wstore.h).
void exports_planner_convbnsiluworld_plan_load_weights(convbnsiluworld_string_t *weight_id, float epsilon,
    convbnsiluworld_list_f32_t *weights, convbnsiluworld_list_f32_t *bias, convbnsiluworld_list_f32_t *scale,
    convbnsiluworld_list_f32_t *beta, convbnsiluworld_list_f32_t *mean, convbnsiluworld_list_f32_t *var) {
    ws_entry *e = ws_put(weight_id->ptr, weight_id->len);
    e->w = weights->ptr;                                  // fica com a lista (sem cópia)
    if (bias->len > 0) e->bias = bias->ptr; else free(bias->ptr);
    ws_bn(e, epsilon, scale->ptr, scale->len, beta->ptr, mean->ptr, var->ptr);
    convbnsiluworld_string_free(weight_id);
}

// 10/12: conv com os pesos guardados. Cria a saída (img->output pode vir vazio)
// e devolve a entrada VAZIA (o grupo só usa a saída).
void exports_planner_convbnsiluworld_plan_convbnsilu_w(convbnsiluworld_string_t *weight_id,
    uint32_t c_out, uint32_t c_in, uint32_t h_in, uint32_t w_in, uint32_t kh, uint32_t kw,
    uint32_t stride, uint32_t padding, uint32_t groups,
    exports_planner_convbnsiluworld_plan_data_t *img, exports_planner_convbnsiluworld_plan_data_t *ret) {
    PROF_BEGIN
    ws_entry *e = ws_get_or_die(weight_id->ptr, weight_id->len, "convbnsilu");
    if (groups == 0) groups = 1;
    size_t oh = (h_in + 2 * padding - kh) / stride + 1, ow = (w_in + 2 * padding - kw) / stride + 1;
    size_t n_out = (size_t)c_out * oh * ow;
    float *out = img->output.len >= n_out ? img->output.ptr : NULL;
    if (!out) {
        free(img->output.ptr);
        out = (float *)malloc(n_out * sizeof(float));
    }
    conv_cpu(img->input.ptr, e->w, e->bias, e->a, e->b, 2, out,
             (int)c_out, (int)c_in, (int)h_in, (int)w_in, (int)kh, (int)kw,
             (int)stride, (int)padding, (int)groups);
    *ret = *img;
    free(img->input.ptr);
    ret->input.ptr = NULL;
    ret->input.len = 0;
    ret->output.ptr = out;
    ret->output.len = n_out;
    convbnsiluworld_string_free(weight_id);
    PROF_END(ret);
}
