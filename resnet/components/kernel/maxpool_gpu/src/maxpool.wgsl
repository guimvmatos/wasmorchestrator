// MaxPool 2D. 08/12: 1-D, um thread por saída, WG do perfil da placa.
override WG: u32 = 256u;
struct Params {
    channels: u32, h_in: u32, w_in: u32, kh: u32, kw: u32,
    stride: u32, padding: u32, out_h: u32, out_w: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_tensor: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_tensor: array<f32>;
@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * WG;
    let hw = params.out_h * params.out_w;
    if (i >= params.channels * hw) { return; }
    let c = i / hw;
    let r = i - c * hw;
    let y = r / params.out_w;
    let x = r - y * params.out_w;
    // sentinela de "menos infinito" prático (posições de padding nunca vencem)
    var max_val: f32 = -3.4028235e38;
    let base_y = i32(y * params.stride) - i32(params.padding);
    let base_x = i32(x * params.stride) - i32(params.padding);
    let cbase = c * params.h_in * params.w_in;
    for (var ky: u32 = 0u; ky < params.kh; ky = ky + 1u) {
        let iy = base_y + i32(ky);
        if (iy < 0 || iy >= i32(params.h_in)) { continue; }
        for (var kx: u32 = 0u; kx < params.kw; kx = kx + 1u) {
            let ix = base_x + i32(kx);
            if (ix < 0 || ix >= i32(params.w_in)) { continue; }
            max_val = max(max_val, input_tensor[cbase + u32(iy) * params.w_in + u32(ix)]);
        }
    }
    output_tensor[i] = max_val;
}
