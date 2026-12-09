#include "../prof.h" // 07/12
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "addreluworld.h"

// 08/12: Add (tensor x tensor) + Relu fundidos (kernel_type 26): o resíduo do
// ResNet. out = max(0, a + b), sem gravar a soma e relê-la num passo Relu.

void exports_planner_addreluworld_plan_addrelu(
    addreluworld_list_f32_t *a, 
    addreluworld_list_f32_t *b, 
    exports_planner_addreluworld_plan_data_t *result_container, 
    exports_planner_addreluworld_plan_data_t *ret) {
    PROF_BEGIN // 07/12

    size_t size = a->len;

    // Aloca vetor de saída se necessário
    ret->output.ptr = (float*) malloc(size * sizeof(float));
    ret->output.len = size;

    #pragma omp simd
    for (size_t i = 0; i < size; i++) {
        float v = a->ptr[i] + b->ptr[i];
        ret->output.ptr[i] = v > 0.0f ? v : 0.0f;
    }

    // Copia metadados do container
    ret->reply_to = result_container->reply_to;
    ret->current_kernel = result_container->current_kernel;
    ret->request = result_container->request;
    ret->from_step = result_container->from_step;
    ret->model_id = result_container->model_id;

    // Inicializa listas auxiliares
    ret->input.ptr = NULL;
    ret->input.len = 0;
    ret->kernels.ptr = NULL;
    ret->kernels.len = 0;

    // --- 30/10: libera os argumentos recebidos (fix de vazamento de memória) ---
    // No ABI de componentes, a função exportada é DONA dos argumentos: o
    // adapter gerado pelo wit-bindgen não os libera, e o post-return só libera
    // o valor de RETORNO. Sem isso, cada chamada vazava os buffers de entrada
    // na memória linear do kernel até estourar os 4 GiB do wasm32
    // (cabi_realloc -> abort). Não liberado aqui: reply_to vai no retorno.
    addreluworld_list_f32_free(a);
    addreluworld_list_f32_free(b);
    addreluworld_list_f32_free(&result_container->input);
    addreluworld_list_f32_free(&result_container->output);
    addreluworld_list_u8_free(&result_container->kernels);
    PROF_END(ret); // 07/12
}
