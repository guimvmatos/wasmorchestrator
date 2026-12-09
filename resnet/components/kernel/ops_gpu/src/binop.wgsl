// P = [len_a, len_b, op]; out[i] = a[i] op b[i % len_b] (broadcast por módulo, igual aos kernels C)
// op: 0 add, 1 sub, 2 mul, 3 div, 4 add+relu. WG = perfil da placa.
// (08/12: o Add de resíduo também vem daqui; o crate add_gpu foi aposentado.)
override WG: u32 = 256u;
@group(0) @binding(0) var<storage, read> P: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * WG;
    if (i >= P[0]) { return; }
    let x = a[i];
    let y = b[i % P[1]];
    var r: f32;
    switch P[2] {
        case 0u: { r = x + y; }
        case 1u: { r = x - y; }
        case 2u: { r = x * y; }
        case 3u: { r = x / y; }
        default: { r = max(x + y, 0.0); }
    }
    o[i] = r;
}
