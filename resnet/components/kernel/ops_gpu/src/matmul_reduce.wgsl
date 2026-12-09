// Soma das faixas do split-K do MatMul: P = [M, K, N, batch, ksplit, ktper].
override WG: u32 = 256u;
@group(0) @binding(0) var<storage, read> P: array<u32>;
@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let total = P[0] * P[2] * P[3];
    let i = g.x + g.y * nw.x * WG;
    if (i >= total) { return; }
    var s = 0.0;
    for (var f = 0u; f < P[4]; f = f + 1u) { s = s + part[f * total + i]; }
    o[i] = s;
}
