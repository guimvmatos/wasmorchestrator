#include "../prof.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "../cpu_common/conv_cpu.h"
#include "../cpu_common/wstore.h"
#include "convbnsiluaddworld.h"

// 11/12: Conv (+BN opcional) + SiLU + Add do resíduo (kernel_type 27).
// Mesma convolução do convbnsilu (cpu_common/conv_cpu.h, act 2) e, no fim,
// out += res (o outro ramo do Add, mesmo tamanho da saída).

void exports_planner_convbnsiluaddworld_plan_load_weights(convbnsiluaddworld_string_t *weight_id, float epsilon,
    convbnsiluaddworld_list_f32_t *weights, convbnsiluaddworld_list_f32_t *bias, convbnsiluaddworld_list_f32_t *scale,
    convbnsiluaddworld_list_f32_t *beta, convbnsiluaddworld_list_f32_t *mean, convbnsiluaddworld_list_f32_t *var) {
    ws_entry *e = ws_put(weight_id->ptr, weight_id->len);
    e->w = weights->ptr;
    if (bias->len > 0) e->bias = bias->ptr; else free(bias->ptr);
    ws_bn(e, epsilon, scale->ptr, scale->len, beta->ptr, mean->ptr, var->ptr);
    convbnsiluaddworld_string_free(weight_id);
}

void exports_planner_convbnsiluaddworld_plan_convbnsiluadd_w(convbnsiluaddworld_string_t *weight_id,
    uint32_t c_out, uint32_t c_in, uint32_t h_in, uint32_t w_in, uint32_t kh, uint32_t kw,
    uint32_t stride, uint32_t padding, uint32_t groups,
    exports_planner_convbnsiluaddworld_plan_data_t *img, convbnsiluaddworld_list_f32_t *res,
    exports_planner_convbnsiluaddworld_plan_data_t *ret) {
    PROF_BEGIN
    ws_entry *e = ws_get_or_die(weight_id->ptr, weight_id->len, "convbnsiluadd");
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
    if (res->len != n_out) {
        fprintf(stderr, "convbnsiluadd: resíduo com %zu floats, saída com %zu\n", res->len, n_out);
        abort();
    }
    for (size_t i = 0; i < n_out; i++) out[i] += res->ptr[i];
    *ret = *img;
    free(img->input.ptr);
    ret->input.ptr = NULL;
    ret->input.len = 0;
    ret->output.ptr = out;
    ret->output.len = n_out;
    convbnsiluaddworld_list_f32_free(res);
    convbnsiluaddworld_string_free(weight_id);
    PROF_END(ret);
}
