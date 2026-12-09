// GlobalAveragePool. 08/12: um workgroup por canal; as WG threads somam juntas
// (leitura contígua) e reduzem na memória do workgroup. WG do perfil (redução).
override WG: u32 = 256u;
struct Params { channels: u32, spatial_size: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_tensor: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_tensor: array<f32>;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) t: u32) {
    let c = wid.x + wid.y * nw.x;
    let valid = c < params.channels;
    var s = 0.0;
    if (valid) {
        let base = c * params.spatial_size;
        for (var i = t; i < params.spatial_size; i = i + WG) { s = s + input_tensor[base + i]; }
    }
    part[t] = s;
    workgroupBarrier();
    for (var h = WG / 2u; h > 0u; h = h / 2u) {
        if (t < h) { part[t] = part[t] + part[t + h]; }
        workgroupBarrier();
    }
    if (t == 0u && valid) { output_tensor[c] = part[0] / f32(params.spatial_size); }
}
