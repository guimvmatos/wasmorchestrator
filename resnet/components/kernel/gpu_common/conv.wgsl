// 08/12 (v2): shader único de convolução para conv / convbn / convbnrelu / convbnsilu.
//
// Caminhos (o host escolhe por camada):
//   main        GEMM implícito em blocos 64x64x16, K inteiro, epílogo direto.
//   main_split  idem, mas cada workgroup faz só uma faixa de K (split-K) e grava
//               somas parciais em `scratch`; `split_reduce` soma as faixas e
//               aplica o epílogo. Usado quando a camada tem poucos blocos de
//               saída (ex.: 7x7x512 -> 8 workgroups numa GPU de 20+ SMs).
//   wino_*      Winograd F(2x2,3x3) para conv 3x3, stride 1, sem grupos:
//               wino_wt (pesos -> U, uma vez), wino_in (entrada -> V),
//               wino_gemm (16 GEMMs U x V -> M, mesmo bloco 64x64x16),
//               wino_out (M -> saída + epílogo). 2,25x menos multiplicações.
//   direct      um thread por saída (depthwise / c_out por grupo < 16).
//
// Bloco: workgroup 16x16 = 256 threads, 4x4 saídas por thread (linhas
// 4*ty..4*ty+3, colunas 4*tx..4*tx+3). Memória do workgroup em vec4: cada
// passo de k faz 2 leituras vec4 e 16 multiplica-soma. Os valores do próximo
// bloco são lidos da memória global para registradores antes de calcular o
// bloco atual (esconde a latência). Só recursos do WebGPU padrão, dentro dos
// limites padrão (256 threads/workgroup, 8 KB de memória de workgroup, até 7
// buffers de armazenamento): roda em qualquer fabricante.
//
// Epílogo comum: v = acc*a[c] + b[c]; act 0 nada, 1 relu, 2 silu, 3 silu + resíduo (11/12).
struct ConvParams {
    c_out: u32,
    c_in: u32,
    h_in: u32,
    w_in: u32,
    kh: u32,
    kw: u32,
    stride: u32,
    padding: u32,
    out_h: u32,
    out_w: u32,
    groups: u32,
    act: u32,
    ksplit: u32,   // main_split: número de faixas de K
    ktper: u32,    // main_split: blocos de K (16) por faixa
    tiles_h: u32,  // winograd: blocos 2x2 na altura
    tiles_w: u32,  // winograd: blocos 2x2 na largura
};

@group(0) @binding(0) var<uniform> params: ConvParams;
@group(0) @binding(1) var<storage, read> input_tensor: array<f32>;
@group(0) @binding(2) var<storage, read> weights_tensor: array<f32>;   // winograd: U
@group(0) @binding(3) var<storage, read> bn_a: array<f32>;
@group(0) @binding(4) var<storage, read> bn_b: array<f32>;
@group(0) @binding(5) var<storage, read_write> output_tensor: array<f32>;
@group(0) @binding(6) var<storage, read_write> scratch: array<f32>;    // parciais do split-K / V do winograd
@group(0) @binding(7) var<storage, read_write> scratch2: array<f32>;   // U (wino_wt) / M do winograd
// 11/12: resíduo (convbnsiluadd, act 3): somado depois da SiLU. Nos outros, buffer vazio.
@group(0) @binding(8) var<storage, read> res_tensor: array<f32>;

var<workgroup> As: array<vec4<f32>, 256>; // [k(16)][m/4(16)]
var<workgroup> Bs: array<vec4<f32>, 256>; // [k(16)][n/4(16)]

fn epilogue(acc: f32, co: u32, idx: u32) -> f32 {
    var v = acc * bn_a[co] + bn_b[co];
    if (params.act == 1u) {
        v = max(v, 0.0);
    } else if (params.act == 2u) {
        v = v / (1.0 + exp(-v));
    } else if (params.act == 3u) {
        v = v / (1.0 + exp(-v)) + res_tensor[idx];
    }
    return v;
}

// ---- carga dos blocos -------------------------------------------------------
// mode 0: conv implícita (A = pesos [co][K], B = im2col da entrada)
// mode 1: winograd (A = U[e][co][ci], B = V[e][ci][P])
struct Gemm {
    mode: u32,
    M: u32,        // linhas válidas (canais de saída do grupo)
    N: u32,        // colunas válidas (pixels / blocos winograd)
    K: u32,
    a_base: u32,   // deslocamento da linha 0 de A
    b_base: u32,   // winograd: deslocamento de V[e][0][0]
    ci_base: u32,  // conv: primeiro canal de entrada do grupo
    m0: u32,
    n0: u32,
};

fn load_a(g: Gemm, idx: u32, k0: u32) -> f32 {
    let m = idx / 16u;
    let k = idx % 16u;
    let gm = g.m0 + m;
    let gk = k0 + k;
    if (gm < g.M && gk < g.K) {
        return weights_tensor[g.a_base + gm * g.K + gk];
    }
    return 0.0;
}

fn load_b(g: Gemm, idx: u32, k0: u32) -> f32 {
    let k = idx / 64u;
    let n = idx % 64u;
    let gk = k0 + k;
    let gn = g.n0 + n;
    if (gk >= g.K || gn >= g.N) {
        return 0.0;
    }
    if (g.mode == 1u) {
        return scratch[g.b_base + gk * g.N + gn];
    }
    let khw = params.kh * params.kw;
    var ci = gk;
    var ki = 0u;
    var kj = 0u;
    if (khw != 1u) {
        ci = gk / khw;
        let rr = gk - ci * khw;
        ki = rr / params.kw;
        kj = rr - ki * params.kw;
    }
    let oy = gn / params.out_w;
    let ox = gn - oy * params.out_w;
    let iy = i32(oy * params.stride + ki) - i32(params.padding);
    let ix = i32(ox * params.stride + kj) - i32(params.padding);
    if (iy < 0 || iy >= i32(params.h_in) || ix < 0 || ix >= i32(params.w_in)) {
        return 0.0;
    }
    return input_tensor[(g.ci_base + ci) * params.h_in * params.w_in + u32(iy) * params.w_in + u32(ix)];
}

// ---- núcleo: soma sobre os blocos de K [kt0, kt1) ----------------------------
// Devolve as 16 somas da thread (linha i = acc[i], colunas em vec4).
fn gemm_core(g: Gemm, tid: u32, tx: u32, ty: u32, kt0: u32, kt1: u32) -> array<vec4<f32>, 4> {
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var ra: array<f32, 4>;
    var rb: array<f32, 4>;
    // primeiro bloco para os registradores
    for (var r = 0u; r < 4u; r = r + 1u) {
        ra[r] = load_a(g, tid + r * 256u, kt0 * 16u);
        rb[r] = load_b(g, tid + r * 256u, kt0 * 16u);
    }
    for (var t = kt0; t < kt1; t = t + 1u) {
        // registradores -> memória do workgroup
        for (var r = 0u; r < 4u; r = r + 1u) {
            let ia = tid + r * 256u;
            let ma = ia / 16u;
            let ka = ia % 16u;
            As[ka * 16u + ma / 4u][ma % 4u] = ra[r];
            let kb = ia / 64u;
            let nb = ia % 64u;
            Bs[kb * 16u + nb / 4u][nb % 4u] = rb[r];
        }
        workgroupBarrier();
        // próximo bloco da memória global enquanto calcula este
        if (t + 1u < kt1) {
            for (var r = 0u; r < 4u; r = r + 1u) {
                ra[r] = load_a(g, tid + r * 256u, (t + 1u) * 16u);
                rb[r] = load_b(g, tid + r * 256u, (t + 1u) * 16u);
            }
        }
        for (var k = 0u; k < 16u; k = k + 1u) {
            let a = As[k * 16u + ty];
            let b = Bs[k * 16u + tx];
            acc0 = acc0 + a.x * b;
            acc1 = acc1 + a.y * b;
            acc2 = acc2 + a.z * b;
            acc3 = acc3 + a.w * b;
        }
        workgroupBarrier();
    }
    return array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
}

fn conv_gemm(wid: vec3<u32>, gidx: u32) -> Gemm {
    let cin_pg = params.c_in / params.groups;
    let cout_pg = params.c_out / params.groups;
    var g: Gemm;
    g.mode = 0u;
    g.M = cout_pg;
    g.N = params.out_h * params.out_w;
    g.K = cin_pg * params.kh * params.kw;
    g.a_base = gidx * cout_pg * g.K;
    g.b_base = 0u;
    g.ci_base = gidx * cin_pg;
    g.m0 = wid.y * 64u;
    g.n0 = wid.x * 64u;
    return g;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(local_invocation_index) tid: u32) {
    let g = conv_gemm(wid, wid.z);
    let nt = (g.K + 15u) / 16u;
    let acc = gemm_core(g, tid, lid.x, lid.y, 0u, nt);
    let co_base = wid.z * g.M;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let gm = g.m0 + lid.y * 4u + i;
        if (gm < g.M) {
            let co = co_base + gm;
            for (var j = 0u; j < 4u; j = j + 1u) {
                let gn = g.n0 + lid.x * 4u + j;
                if (gn < g.N) {
                    output_tensor[co * g.N + gn] = epilogue(acc[i][j], co, co * g.N + gn);
                }
            }
        }
    }
}

// wid.z = grupo * ksplit + faixa. Parciais: scratch[(faixa * c_out + co) * N + n].
@compute @workgroup_size(16, 16, 1)
fn main_split(@builtin(workgroup_id) wid: vec3<u32>,
              @builtin(local_invocation_id) lid: vec3<u32>,
              @builtin(local_invocation_index) tid: u32) {
    let s = wid.z % params.ksplit;
    let gidx = wid.z / params.ksplit;
    let g = conv_gemm(wid, gidx);
    let nt = (g.K + 15u) / 16u;
    let kt0 = min(s * params.ktper, nt);
    let kt1 = min(kt0 + params.ktper, nt);
    let acc = gemm_core(g, tid, lid.x, lid.y, kt0, kt1);
    let co_base = gidx * g.M;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let gm = g.m0 + lid.y * 4u + i;
        if (gm < g.M) {
            let co = co_base + gm;
            for (var j = 0u; j < 4u; j = j + 1u) {
                let gn = g.n0 + lid.x * 4u + j;
                if (gn < g.N) {
                    scratch[(s * params.c_out + co) * g.N + gn] = acc[i][j];
                }
            }
        }
    }
}

// Um thread por saída: soma as faixas e aplica o epílogo.
@compute @workgroup_size(256, 1, 1)
fn split_reduce(@builtin(global_invocation_id) gid: vec3<u32>,
                @builtin(num_workgroups) nw: vec3<u32>) {
    let N = params.out_h * params.out_w;
    let total = params.c_out * N;
    let i = gid.x + gid.y * nw.x * 256u;
    if (i >= total) {
        return;
    }
    var s = 0.0;
    for (var f = 0u; f < params.ksplit; f = f + 1u) {
        s = s + scratch[f * total + i];
    }
    output_tensor[i] = epilogue(s, i / N, i);
}

// ---- Winograd F(2x2,3x3) -----------------------------------------------------
// U[e][co][ci] = (G g G^T)[e], G = [[1,0,0],[.5,.5,.5],[.5,-.5,.5],[0,0,1]]
// Um thread por (co, ci). Grava em scratch2 (buffer persistente da camada).
@compute @workgroup_size(256, 1, 1)
fn wino_wt(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(num_workgroups) nw: vec3<u32>) {
    let i = gid.x + gid.y * nw.x * 256u;
    let cin = params.c_in;
    let cout = params.c_out;
    if (i >= cout * cin) {
        return;
    }
    let co = i / cin;
    let ci = i - co * cin;
    let base = (co * cin + ci) * 9u;
    var g: array<f32, 9>;
    for (var q = 0u; q < 9u; q = q + 1u) {
        g[q] = weights_tensor[base + q];
    }
    // t = G g (4x3)
    var t: array<f32, 12>;
    for (var c = 0u; c < 3u; c = c + 1u) {
        let g0 = g[c];
        let g1 = g[3u + c];
        let g2 = g[6u + c];
        t[c] = g0;
        t[3u + c] = 0.5 * (g0 + g1 + g2);
        t[6u + c] = 0.5 * (g0 - g1 + g2);
        t[9u + c] = g2;
    }
    // u = t G^T (4x4)
    for (var r = 0u; r < 4u; r = r + 1u) {
        let t0 = t[r * 3u];
        let t1 = t[r * 3u + 1u];
        let t2 = t[r * 3u + 2u];
        let u = vec4<f32>(t0, 0.5 * (t0 + t1 + t2), 0.5 * (t0 - t1 + t2), t2);
        for (var c = 0u; c < 4u; c = c + 1u) {
            scratch2[((r * 4u + c) * cout + co) * cin + ci] = u[c];
        }
    }
}

// V[e][ci][p] = (B^T d B)[e], d = bloco 4x4 da entrada em (2*ty-pad, 2*tx-pad).
// B^T = [[1,0,-1,0],[0,1,1,0],[0,-1,1,0],[0,1,0,-1]]. Um thread por (ci, p).
@compute @workgroup_size(256, 1, 1)
fn wino_in(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(num_workgroups) nw: vec3<u32>) {
    let P = params.tiles_h * params.tiles_w;
    let i = gid.x + gid.y * nw.x * 256u;
    if (i >= params.c_in * P) {
        return;
    }
    let ci = i / P;
    let p = i - ci * P;
    let th = p / params.tiles_w;
    let tw = p - th * params.tiles_w;
    let y0 = i32(th * 2u) - i32(params.padding);
    let x0 = i32(tw * 2u) - i32(params.padding);
    let cbase = ci * params.h_in * params.w_in;
    var d: array<vec4<f32>, 4>;
    for (var r = 0u; r < 4u; r = r + 1u) {
        let y = y0 + i32(r);
        var row = vec4<f32>(0.0);
        if (y >= 0 && y < i32(params.h_in)) {
            for (var c = 0u; c < 4u; c = c + 1u) {
                let x = x0 + i32(c);
                if (x >= 0 && x < i32(params.w_in)) {
                    row[c] = input_tensor[cbase + u32(y) * params.w_in + u32(x)];
                }
            }
        }
        d[r] = row;
    }
    // t = B^T d (linhas)
    let t0 = d[0] - d[2];
    let t1 = d[1] + d[2];
    let t2 = d[2] - d[1];
    let t3 = d[1] - d[3];
    var t = array<vec4<f32>, 4>(t0, t1, t2, t3);
    let cin = params.c_in;
    for (var r = 0u; r < 4u; r = r + 1u) {
        let v = t[r];
        // v B (colunas)
        let u = vec4<f32>(v.x - v.z, v.y + v.z, v.z - v.y, v.y - v.w);
        for (var c = 0u; c < 4u; c = c + 1u) {
            scratch[((r * 4u + c) * cin + ci) * P + p] = u[c];
        }
    }
}

// M[e] = U[e] (c_out x c_in) x V[e] (c_in x P), mesmo bloco 64x64x16; wid.z = e.
@compute @workgroup_size(16, 16, 1)
fn wino_gemm(@builtin(workgroup_id) wid: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>,
             @builtin(local_invocation_index) tid: u32) {
    let P = params.tiles_h * params.tiles_w;
    let e = wid.z;
    var g: Gemm;
    g.mode = 1u;
    g.M = params.c_out;
    g.N = P;
    g.K = params.c_in;
    g.a_base = e * params.c_out * params.c_in;
    g.b_base = e * params.c_in * P;
    g.ci_base = 0u;
    g.m0 = wid.y * 64u;
    g.n0 = wid.x * 64u;
    let nt = (g.K + 15u) / 16u;
    let acc = gemm_core(g, tid, lid.x, lid.y, 0u, nt);
    for (var i = 0u; i < 4u; i = i + 1u) {
        let gm = g.m0 + lid.y * 4u + i;
        if (gm < g.M) {
            for (var j = 0u; j < 4u; j = j + 1u) {
                let gn = g.n0 + lid.x * 4u + j;
                if (gn < g.N) {
                    scratch2[(e * g.M + gm) * P + gn] = acc[i][j];
                }
            }
        }
    }
}

// Y = A^T M A, A^T = [[1,1,1,0],[0,1,-1,-1]] -> bloco 2x2 da saída + epílogo.
// Um thread por (co, p).
@compute @workgroup_size(256, 1, 1)
fn wino_out(@builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(num_workgroups) nw: vec3<u32>) {
    let P = params.tiles_h * params.tiles_w;
    let i = gid.x + gid.y * nw.x * 256u;
    let cout = params.c_out;
    if (i >= cout * P) {
        return;
    }
    let co = i / P;
    let p = i - co * P;
    var m: array<vec4<f32>, 4>;
    for (var r = 0u; r < 4u; r = r + 1u) {
        var row: vec4<f32>;
        for (var c = 0u; c < 4u; c = c + 1u) {
            row[c] = scratch2[((r * 4u + c) * cout + co) * P + p];
        }
        m[r] = row;
    }
    // t = A^T m (2x4)
    let t0 = m[0] + m[1] + m[2];
    let t1 = m[1] - m[2] - m[3];
    // y = t A (2x2)
    let y00 = t0.x + t0.y + t0.z;
    let y01 = t0.y - t0.z - t0.w;
    let y10 = t1.x + t1.y + t1.z;
    let y11 = t1.y - t1.z - t1.w;
    let th = p / params.tiles_w;
    let tw = p - th * params.tiles_w;
    let oy = th * 2u;
    let ox = tw * 2u;
    let ob = co * params.out_h * params.out_w;
    output_tensor[ob + oy * params.out_w + ox] = epilogue(y00, co, ob + oy * params.out_w + ox);
    if (ox + 1u < params.out_w) {
        output_tensor[ob + oy * params.out_w + ox + 1u] = epilogue(y01, co, ob + oy * params.out_w + ox + 1u);
    }
    if (oy + 1u < params.out_h) {
        output_tensor[ob + (oy + 1u) * params.out_w + ox] = epilogue(y10, co, ob + (oy + 1u) * params.out_w + ox);
        if (ox + 1u < params.out_w) {
            output_tensor[ob + (oy + 1u) * params.out_w + ox + 1u] = epilogue(y11, co, ob + (oy + 1u) * params.out_w + ox + 1u);
        }
    }
}

// Caminho direto: um thread por saída.
@compute @workgroup_size(8, 8, 4)
fn direct(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let out_x = global_id.x;
    let out_y = global_id.y;
    let co    = global_id.z;
    if (out_x >= params.out_w || out_y >= params.out_h || co >= params.c_out) {
        return;
    }
    let cin_per_group = params.c_in / params.groups;
    let cout_per_group = params.c_out / params.groups;
    let ci_offset = (co / cout_per_group) * cin_per_group;
    let in_base_h = i32(out_y * params.stride) - i32(params.padding);
    let in_base_w = i32(out_x * params.stride) - i32(params.padding);
    let khw = params.kh * params.kw;
    var sum: f32 = 0.0;
    for (var ci: u32 = 0u; ci < cin_per_group; ci = ci + 1u) {
        let in_c = (ci_offset + ci) * (params.h_in * params.w_in);
        let w_c = co * (cin_per_group * khw) + ci * khw;
        for (var ki: u32 = 0u; ki < params.kh; ki = ki + 1u) {
            let in_h = in_base_h + i32(ki);
            if (in_h < 0 || in_h >= i32(params.h_in)) { continue; }
            for (var kj: u32 = 0u; kj < params.kw; kj = kj + 1u) {
                let in_w = in_base_w + i32(kj);
                if (in_w >= 0 && in_w < i32(params.w_in)) {
                    sum = sum + input_tensor[in_c + u32(in_h) * params.w_in + u32(in_w)]
                              * weights_tensor[w_c + ki * params.kw + kj];
                }
            }
        }
    }
    let oi = co * (params.out_h * params.out_w) + out_y * params.out_w + out_x;
    output_tensor[oi] = epilogue(sum, co, oi);
}

// ---- Winograd F(4x4,3x3) (11/12) ---------------------------------------------
// Bloco de entrada 6x6 -> saída 4x4; 36 GEMMs (wino_gemm com wid.z = 0..35).
// 36 multiplicações por 16 saídas (direto: 144; F(2x2): 64) -> 4x menos que
// o direto, 1,78x menos que o F(2x2). Matrizes de Lavin & Gray (2016).
// tiles_h/tiles_w = blocos 4x4 da saída. Layout:
//   U[e][co][ci] em scratch2 (buffer da camada), V[e][ci][P] em scratch,
//   M[e][co][P] em scratch2 (buffer de trabalho), e = r*6 + c.
fn wg4_g(x0: f32, x1: f32, x2: f32) -> array<f32, 6> {
    return array<f32, 6>(
        0.25 * x0,
        -(x0 + x1 + x2) / 6.0,
        -(x0 - x1 + x2) / 6.0,
        x0 / 24.0 + x1 / 12.0 + x2 / 6.0,
        x0 / 24.0 - x1 / 12.0 + x2 / 6.0,
        x2);
}

fn wg4_bt(x: array<f32, 6>) -> array<f32, 6> {
    return array<f32, 6>(
        4.0 * x[0] - 5.0 * x[2] + x[4],
        -4.0 * x[1] - 4.0 * x[2] + x[3] + x[4],
        4.0 * x[1] - 4.0 * x[2] - x[3] + x[4],
        -2.0 * x[1] - x[2] + 2.0 * x[3] + x[4],
        2.0 * x[1] - x[2] - 2.0 * x[3] + x[4],
        4.0 * x[1] - 5.0 * x[3] + x[5]);
}

fn wg4_at(x: array<f32, 6>) -> vec4<f32> {
    return vec4<f32>(
        x[0] + x[1] + x[2] + x[3] + x[4],
        x[1] - x[2] + 2.0 * x[3] - 2.0 * x[4],
        x[1] + x[2] + 4.0 * x[3] + 4.0 * x[4],
        x[1] - x[2] + 8.0 * x[3] - 8.0 * x[4] + x[5]);
}

// U = G g G^T (6x6). Um thread por (co, ci).
@compute @workgroup_size(256, 1, 1)
fn wino4_wt(@builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(num_workgroups) nw: vec3<u32>) {
    let i = gid.x + gid.y * nw.x * 256u;
    let cin = params.c_in;
    let cout = params.c_out;
    if (i >= cout * cin) {
        return;
    }
    let co = i / cin;
    let ci = i - co * cin;
    let base = (co * cin + ci) * 9u;
    // colunas: t[r][c] = (G g)[r][c]
    var t: array<array<f32, 3>, 6>;
    for (var c = 0u; c < 3u; c = c + 1u) {
        let col = wg4_g(weights_tensor[base + c], weights_tensor[base + 3u + c], weights_tensor[base + 6u + c]);
        for (var r = 0u; r < 6u; r = r + 1u) {
            t[r][c] = col[r];
        }
    }
    for (var r = 0u; r < 6u; r = r + 1u) {
        let u = wg4_g(t[r][0], t[r][1], t[r][2]);
        for (var c = 0u; c < 6u; c = c + 1u) {
            scratch2[((r * 6u + c) * cout + co) * cin + ci] = u[c];
        }
    }
}

// V = B^T d B, d = bloco 6x6 da entrada em (4*th - pad, 4*tw - pad). Um thread por (ci, p).
@compute @workgroup_size(256, 1, 1)
fn wino4_in(@builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(num_workgroups) nw: vec3<u32>) {
    let P = params.tiles_h * params.tiles_w;
    let i = gid.x + gid.y * nw.x * 256u;
    if (i >= params.c_in * P) {
        return;
    }
    let ci = i / P;
    let p = i - ci * P;
    let th = p / params.tiles_w;
    let tw = p - th * params.tiles_w;
    let y0 = i32(th * 4u) - i32(params.padding);
    let x0 = i32(tw * 4u) - i32(params.padding);
    let cbase = ci * params.h_in * params.w_in;
    var d: array<array<f32, 6>, 6>;
    for (var r = 0u; r < 6u; r = r + 1u) {
        let y = y0 + i32(r);
        for (var c = 0u; c < 6u; c = c + 1u) {
            let x = x0 + i32(c);
            var v = 0.0;
            if (y >= 0 && y < i32(params.h_in) && x >= 0 && x < i32(params.w_in)) {
                v = input_tensor[cbase + u32(y) * params.w_in + u32(x)];
            }
            d[r][c] = v;
        }
    }
    // colunas: t = B^T d
    var t: array<array<f32, 6>, 6>;
    for (var c = 0u; c < 6u; c = c + 1u) {
        let col = wg4_bt(array<f32, 6>(d[0][c], d[1][c], d[2][c], d[3][c], d[4][c], d[5][c]));
        for (var r = 0u; r < 6u; r = r + 1u) {
            t[r][c] = col[r];
        }
    }
    let cin = params.c_in;
    for (var r = 0u; r < 6u; r = r + 1u) {
        let v = wg4_bt(t[r]);
        for (var c = 0u; c < 6u; c = c + 1u) {
            scratch[((r * 6u + c) * cin + ci) * P + p] = v[c];
        }
    }
}

// Y = A^T M A -> bloco 4x4 da saída + epílogo. Um thread por (co, p).
@compute @workgroup_size(256, 1, 1)
fn wino4_out(@builtin(global_invocation_id) gid: vec3<u32>,
             @builtin(num_workgroups) nw: vec3<u32>) {
    let P = params.tiles_h * params.tiles_w;
    let i = gid.x + gid.y * nw.x * 256u;
    let cout = params.c_out;
    if (i >= cout * P) {
        return;
    }
    let co = i / P;
    let p = i - co * P;
    // colunas: t = A^T m (4x6)
    var t: array<array<f32, 6>, 4>;
    for (var c = 0u; c < 6u; c = c + 1u) {
        var col: array<f32, 6>;
        for (var r = 0u; r < 6u; r = r + 1u) {
            col[r] = scratch2[((r * 6u + c) * cout + co) * P + p];
        }
        let o = wg4_at(col);
        t[0][c] = o.x;
        t[1][c] = o.y;
        t[2][c] = o.z;
        t[3][c] = o.w;
    }
    let th = p / params.tiles_w;
    let tw = p - th * params.tiles_w;
    let oy = th * 4u;
    let ox = tw * 4u;
    let ob = co * params.out_h * params.out_w;
    for (var r = 0u; r < 4u; r = r + 1u) {
        if (oy + r >= params.out_h) {
            break;
        }
        let y = wg4_at(t[r]);
        for (var c = 0u; c < 4u; c = c + 1u) {
            if (ox + c < params.out_w) {
                output_tensor[ob + (oy + r) * params.out_w + ox + c] = epilogue(y[c], co, ob + (oy + r) * params.out_w + ox + c);
            }
        }
    }
}
