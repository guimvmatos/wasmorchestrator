// P = [n, op]; op 0 = sigmoid, 1 = silu, 2 = relu (08/12: relu passa a vir daqui;
// o crate relu_gpu foi aposentado). WG = tamanho do workgroup (perfil da placa).
override WG: u32 = 256u;
@group(0) @binding(0) var<storage, read> P: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * WG;
    if (i >= P[0]) { return; }
    let x = a[i];
    switch P[1] {
        case 0u: { o[i] = 1.0 / (1.0 + exp(-x)); }
        case 1u: { o[i] = x / (1.0 + exp(-x)); }
        default: { o[i] = max(x, 0.0); }
    }
}
