// 08/12: Gemm (camada densa, lote 1) = GEMV.
// Antes: um thread por neurônio de saída, cada thread varria a sua linha de
// pesos sozinho -> threads vizinhas liam endereços distantes in_features
// floats (sem coalescência), e só out_features threads no total.
// Agora: um workgroup de WG threads (perfil da placa, redução) por neurônio. As threads leem a linha de
// pesos juntas (thread t lê j = t, t+WG, ...: leitura contígua), cada uma
// acumula a sua parte e o workgroup soma por redução em memória compartilhada.
struct GemmParams {
    in_features: u32,
    out_features: u32,
};

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read> input_tensor: array<f32>;
@group(0) @binding(2) var<storage, read> weights_tensor: array<f32>;
@group(0) @binding(3) var<storage, read> bias_tensor: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_tensor: array<f32>;

override WG: u32 = 256u; // perfil da placa (redução)
var<workgroup> part: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) t: u32) {
    let i = wid.x + wid.y * nw.x; // neurônio de saída (grade 2D se > 65535)
    let valid = i < params.out_features;
    var s = 0.0;
    if (valid) {
        let base = i * params.in_features;
        for (var j = t; j < params.in_features; j = j + WG) {
            s = s + input_tensor[j] * weights_tensor[base + j];
        }
    }
    part[t] = s;
    workgroupBarrier();
    for (var h = WG / 2u; h > 0u; h = h / 2u) {
        if (t < h) {
            part[t] = part[t] + part[t + h];
        }
        workgroupBarrier();
    }
    if (t == 0u && valid) {
        output_tensor[i] = part[0] + bias_tensor[i];
    }
}
