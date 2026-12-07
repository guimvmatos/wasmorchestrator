# Plano para reduzir o tempo de inferência do ROAM (07/12/2026)

Ordem por retorno esperado. Nenhum item foi medido ainda: as estimativas de ganho vêm do código atual e dos números do paper.

## 0. Medir antes (decide a ordem dos itens abaixo)
- Os logs dos grupos já registram `kernel_call` por passo. Uma rodada curta de R18F na T1000 e na L40S, com a soma por operador, mostra se o tempo é de **computação** (conv) ou de **overhead por passo** (chamada entre componentes, envio à GPU, alocação).
- Na L40S, 11,3 ms contra 0,50 ms do ORT CUDA para ~1,8 GFLOP sugere overhead (a conta levaria microssegundos). Na T1000 e na iGPU, provavelmente computação.
- É também a decomposição por estágio citada no Future work do paper: operador, runtime WASM, cópias do Canonical ABI, envio/sincronização WebGPU, transporte e receiver.
- Para medir sem distorcer: uma chave para desligar o log por passo (o trace de 01/12 faz um parse de JSON a mais por linha).

## 1. GPU
1. **Um envio por segmento, não por operador.** Hoje cada kernel cria o próprio encoder e chama `queue().submit()` (ex.: `kernel/convbnrelu_gpu/src/lib.rs`). Gravar todos os passos consecutivos de GPU num encoder só e enviar uma vez corta o overhead por passo. Exige passar o encoder (ou um "lote") pela interface WIT dos kernels.
2. **Reaproveitar buffers.** Cada passo cria um buffer de saída e um uniform novos. Pool por tamanho, por grupo.
3. **Tiling na convolução.** O shader atual (`convbnrelu.wgsl`) é ingênuo: uma saída por thread, leitura direta da memória global, `if` de borda no laço mais interno. Versão com tiling:
   - blocos da entrada e dos pesos em memória compartilhada do workgroup (`var<workgroup>`);
   - cada thread calcula um bloco de saídas (ex.: 4×4 posições × 4 canais) em registradores;
   - leitura com `vec4`; 3×3 desenrolado; padding explícito no lugar do `if`;
   - pesos reordenados uma vez no upload (layout amigável ao tile).
   Ganho grande onde a GPU é limitada por computação (T1000, iGPU); pequeno na L40S enquanto o item 1 não estiver feito.
4. **Tiling no GEMM/MatMul** (FC do VGG, MatMul do YOLO26n): mesma técnica.
5. **Mais fusão:** Add residual + ReLU no epílogo da conv (ResNets); MaxPool logo após a conv.
6. **FP16 (`shader-f16`)** onde a GPU suportar; conferir o erro contra os limiares 1e-3 / 1e-2.

## 2. CPU
1. **Pesos residentes no kernel (maior ganho na CPU).** A conv de CPU recebe os pesos como `list<f32>` em **toda chamada**: o Canonical ABI copia todos os pesos para a memória do componente a cada passo, e os coeficientes do BN são recalculados a cada vez (`kernel/convbnrelu/convbnrelu.c`). No VGG, ~550 MB copiados por inferência. Na GPU isso já foi resolvido em 10/11 (cache `WC`).
2. **Trocar o algoritmo:** im2col + GEMM em blocos com SIMD128 explícito (`wasm_simd128.h`), pesos reempacotados uma vez. O laço atual, com `if` de borda no laço mais interno, dificilmente é vetorizado. Winograd F(2,3) para 3×3 depois, opcional.
3. **Relaxed SIMD (FMA):** `-mrelaxed-simd`. Confirmar suporte no Wasmtime 48 do runtime.
4. **Multithread: não é possível dentro do componente hoje.**
   - O Wasmtime lista `shared-everything-threads` como proposta não implementada; o component model ainda não tem threads.
   - O modo experimental `-W component-model-threading` (sysroot `experimental-coop-threads`) é cooperativo: não roda em paralelo.
   - **Caminho viável:** paralelismo pelo host. O wasi-gfx-runtime mantém N instâncias do kernel de CPU, uma por thread do host, e cada uma calcula uma fatia dos canais de saída. Funciona com o Wasmtime atual; exige mudança no runtime e uma interface nova. A entrada é copiada para cada instância (pequena perto da conta).
   - Paralelismo entre requisições (vários grupos por nó) aumenta vazão, não reduz latência.

## 3. Sistema (overhead por passo, CPU e GPU)
- Chave para desligar o log por passo nas medições.
- Segmento de CPU como um componente só: passos de CPU consecutivos passam o tensor pelo ABI a cada passo; compor o segmento num módulo eliminaria essas cópias. Mudança de arquitetura; depois.

## Ordem sugerida
1. Medir por operador (item 0).
2. Pesos residentes na CPU (2.1) e um envio por segmento na GPU (1.1): baratos, ganho em todo dispositivo.
3. Tiling da conv e do GEMM na GPU (1.3, 1.4).
4. im2col + GEMM SIMD na CPU (2.2).
5. Paralelismo de CPU pelo host (2.4).
6. FP16 (1.6).

## Fontes
- Wasmtime, status das propostas: https://docs.wasmtime.dev/stability-wasm-proposals.html
- Bytecode Alliance Zulip, "wasi-sdk p2 and pthreads": https://bytecodealliance.github.io/zulip-archive/stream/219900-wasi/topic/wasi-sdk.20p2.20and.20pthreads.html
- rustc, plataforma wasm32-wasip3: https://doc.rust-lang.org/nightly/rustc/platform-support/wasm32-wasip3.html
