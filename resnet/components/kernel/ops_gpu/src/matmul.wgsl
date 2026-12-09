// MatMul em lote com broadcast (matmul.c): P = [M, K, N, batch, ksplit, ktper]; offs = (lhs_off, rhs_off) por lote
// Blocos 16x16 de L e R na memória do workgroup (cada valor carregado é usado 16 vezes).
// 08/12: split-K quando a multiplicação gera menos workgroups do que a placa
// executa ao mesmo tempo (perfil): main_split grava parciais e split_reduce soma.
@group(0) @binding(0) var<storage, read> P: array<u32>;
@group(0) @binding(1) var<storage, read> offs: array<u32>;
@group(0) @binding(2) var<storage, read> l: array<f32>;
@group(0) @binding(3) var<storage, read> r: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;

const T: u32 = 16u;
var<workgroup> Ls: array<f32, 256>; // [m][k]
var<workgroup> Rs: array<f32, 256>; // [k][n]

fn tile_sum(b: u32, m: u32, n: u32, lid: vec3<u32>, kt0: u32, kt1: u32) -> f32 {
    let M = P[0]; let K = P[1]; let N = P[2];
    let lo = offs[2u * b];
    let ro = offs[2u * b + 1u];
    var acc = 0.0;
    for (var t = kt0; t < kt1; t = t + 1u) {
        let kl = t * T + lid.x;
        let kr = t * T + lid.y;
        var lv = 0.0;
        if (m < M && kl < K) { lv = l[lo + m * K + kl]; }
        var rv = 0.0;
        if (n < N && kr < K) { rv = r[ro + kr * N + n]; }
        Ls[lid.y * T + lid.x] = lv;
        Rs[lid.y * T + lid.x] = rv;
        workgroupBarrier();
        for (var k = 0u; k < T; k = k + 1u) {
            acc = acc + Ls[lid.y * T + k] * Rs[k * T + lid.x];
        }
        workgroupBarrier();
    }
    return acc;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let M = P[0]; let K = P[1]; let N = P[2];
    let b = wid.z;
    let n = wid.x * T + lid.x;
    let m = wid.y * T + lid.y;
    let acc = tile_sum(b, m, n, lid, 0u, (K + T - 1u) / T);
    if (m < M && n < N) {
        o[b * M * N + m * N + n] = acc;
    }
}

// wid.z = lote * ksplit + faixa; parciais em o[(faixa * batch + lote) * M * N + ...] (buffer de trabalho)
@compute @workgroup_size(16, 16, 1)
fn main_split(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let M = P[0]; let K = P[1]; let N = P[2]; let batch = P[3]; let ks = P[4]; let ktper = P[5];
    let s = wid.z % ks;
    let b = wid.z / ks;
    let n = wid.x * T + lid.x;
    let m = wid.y * T + lid.y;
    let nt = (K + T - 1u) / T;
    let kt0 = min(s * ktper, nt);
    let kt1 = min(kt0 + ktper, nt);
    let acc = tile_sum(b, m, n, lid, kt0, kt1);
    if (m < M && n < N) {
        o[(s * batch + b) * M * N + m * N + n] = acc;
    }
}
