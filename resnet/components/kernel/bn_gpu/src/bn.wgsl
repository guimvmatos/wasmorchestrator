// BatchNormalization (inferência): out = x * a[c] + b[c], com a/b por canal
// calculados no host (a = scale/sqrt(var+eps); b = beta - mean*a).
// 08/12: 1-D, um thread por elemento, WG do perfil da placa.
override WG: u32 = 256u;
struct BnParams { n: u32, spatial: u32 };
@group(0) @binding(0) var<uniform> params: BnParams;
@group(0) @binding(1) var<storage, read> input_tensor: array<f32>;
@group(0) @binding(2) var<storage, read> bn_a: array<f32>;
@group(0) @binding(3) var<storage, read> bn_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_tensor: array<f32>;
@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * WG;
    if (i >= params.n) { return; }
    let c = i / params.spatial;
    output_tensor[i] = input_tensor[i] * bn_a[c] + bn_b[c];
}
