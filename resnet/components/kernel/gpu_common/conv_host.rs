// ===== gpu_common/conv_host.rs (08/12) =======================================
// Host da convolução, fonte ÚNICA para conv (1), convbn (23), convbnrelu (24)
// e convbnsilu (25): os 4 crates só mudam a ativação do epílogo (ACT) e como
// a/b por canal são montados. Shader: gpu_common/conv.wgsl. Precisa de
// common.rs incluído antes e das constantes KNAME do crate.
//
// Caminhos por camada: main (blocos 64x64x16), split-K (alvo = workgroups que a
// placa executa ao mesmo tempo, do perfil), Winograd F(2x2,3x3), Winograd
// F(4x4,3x3) (11/12) e direct.
const CONV_WGSL: &str = include_str!("conv.wgsl");

/// Grade 1-D dos passes auxiliares do shader da conv (workgroup fixo de 256).
fn cgrid(n: u32) -> (u32, u32, u32) { grid1(n as usize, 256) }
// ---- escolha do caminho por camada (08/12 v2) -------------------------------
/// Abaixo disso (canais de saída por grupo) usa o caminho direto (depthwise).
const TILED_MIN_COUT_PG: u32 = 16;
/// Split-K quando a camada gera menos workgroups do que a placa executa ao
/// mesmo tempo (perfil da placa: wg_conc(), ver common.rs).
fn split_target() -> u32 { wg_conc() }
/// Cada faixa do split-K fica com pelo menos isso de blocos de K (16).
const SPLIT_MIN_KT: u32 = 4;
/// Winograd F(2x2,3x3): 3x3, stride 1, sem grupos, c_in >= 16 e pelo menos
/// isso de blocos 2x2 na saída (7x7 fica no split-K).
const WINO_MIN_CIN: u32 = 16;
const WINO_MIN_TILES: u32 = 48;
/// Limite padrão do WebGPU para um binding de armazenamento (128 MiB).
const MAX_BINDING_BYTES: u64 = 128 << 20;
/// 11/12: Winograd F(4x4,3x3) quando o custo do GEMM (36 GEMMs com N = blocos
/// 4x4, arredondado ao bloco de 64) fica abaixo de WINO4_RATIO x o do F(2x2,3x3)
/// (16 GEMMs com N = blocos 2x2). Ex.: 56x56 e 28x28 -> F(4x4); 14x14 -> F(2x2)
/// (só 16 blocos 4x4: o bloco de 64 ficaria 75% vazio).
const WINO4_RATIO_NUM: u64 = 85;
const WINO4_RATIO_DEN: u64 = 100;

struct Pipes {
    bgl: webgpu::GpuBindGroupLayout,
    _pl: webgpu::GpuPipelineLayout,
    main: webgpu::GpuComputePipeline,
    split: webgpu::GpuComputePipeline,
    reduce: webgpu::GpuComputePipeline,
    wt: webgpu::GpuComputePipeline,
    win: webgpu::GpuComputePipeline,
    wgemm: webgpu::GpuComputePipeline,
    wout: webgpu::GpuComputePipeline,
    wt4: webgpu::GpuComputePipeline,
    win4: webgpu::GpuComputePipeline,
    wout4: webgpu::GpuComputePipeline,
    direct: webgpu::GpuComputePipeline,
    dummy6: webgpu::GpuBuffer,
    dummy7: webgpu::GpuBuffer,
    dummy8: webgpu::GpuBuffer, // 11/12: resíduo vazio (kernels sem act 3)
}

thread_local! {
    static PIPES: RefCell<Option<Pipes>> = RefCell::new(None);
    // buffers de trabalho reaproveitados entre camadas (crescem até o maior)
    static SCR6: RefCell<Option<(u64, webgpu::GpuBuffer)>> = RefCell::new(None);
    static SCR7: RefCell<Option<(u64, webgpu::GpuBuffer)>> = RefCell::new(None);
}

fn bgl_entry(b: u32, t: webgpu::GpuBufferBindingType) -> webgpu::GpuBindGroupLayoutEntry {
    webgpu::GpuBindGroupLayoutEntry {
        binding: b,
        visibility: webgpu::GpuShaderStage::COMPUTE,
        buffer: Some(webgpu::GpuBufferBindingLayout { type_: Some(t), has_dynamic_offset: None, min_binding_size: None }),
        sampler: None,
        texture: None,
        storage_texture: None,
    }
}

fn with_pipes<R>(dev: &webgpu::GpuDevice, f: impl FnOnce(&Pipes) -> R) -> R {
    PIPES.with(|p| {
        if p.borrow().is_none() {
            use webgpu::GpuBufferBindingType as T;
            let bgl = dev.create_bind_group_layout(&webgpu::GpuBindGroupLayoutDescriptor {
                entries: vec![
                    bgl_entry(0, T::Uniform),
                    bgl_entry(1, T::ReadOnlyStorage),
                    bgl_entry(2, T::ReadOnlyStorage),
                    bgl_entry(3, T::ReadOnlyStorage),
                    bgl_entry(4, T::ReadOnlyStorage),
                    bgl_entry(5, T::Storage),
                    bgl_entry(6, T::Storage),
                    bgl_entry(7, T::Storage),
                    bgl_entry(8, T::ReadOnlyStorage), // 11/12: resíduo
                ],
                label: Some(KNAME.to_string()),
            });
            let pl = dev.create_pipeline_layout(&webgpu::GpuPipelineLayoutDescriptor {
                bind_group_layouts: vec![Some(&bgl)],
                immediate_size: None,
                label: Some(KNAME.to_string()),
            });
            let m = dev.create_shader_module(&webgpu::GpuShaderModuleDescriptor {
                label: Some(KNAME.to_string()),
                code: CONV_WGSL.to_string(),
                compilation_hints: None,
            });
            let mk = |entry: &str| dev.create_compute_pipeline(webgpu::GpuComputePipelineDescriptor {
                label: Some(format!("{}_{}", KNAME, entry)),
                layout: webgpu::GpuLayoutMode::Specific(&pl),
                compute: webgpu::GpuProgrammableStage { module: &m, entry_point: Some(entry.to_string()), constants: None },
            });
            let pipes = Pipes {
                main: mk("main"),
                split: mk("main_split"),
                reduce: mk("split_reduce"),
                wt: mk("wino_wt"),
                win: mk("wino_in"),
                wgemm: mk("wino_gemm"),
                wout: mk("wino_out"),
                wt4: mk("wino4_wt"),
                win4: mk("wino4_in"),
                wout4: mk("wino4_out"),
                direct: mk("direct"),
                dummy6: obuf(dev, 4),
                dummy7: obuf(dev, 4),
                dummy8: obuf(dev, 4),
                bgl,
                _pl: pl,
            };
            *p.borrow_mut() = Some(pipes);
        }
        f(p.borrow().as_ref().unwrap())
    })
}

/// Garante um buffer de trabalho com pelo menos `n` floats.
fn scratch(cell: &'static std::thread::LocalKey<RefCell<Option<(u64, webgpu::GpuBuffer)>>>, dev: &webgpu::GpuDevice, n: usize) {
    let need = (n.max(1) * 4) as u64;
    cell.with(|c| {
        let mut c = c.borrow_mut();
        if c.as_ref().map(|(sz, _)| *sz < need).unwrap_or(true) {
            *c = Some((need, obuf(dev, n)));
        }
    })
}

fn entry<'a>(i: u32, b: &'a webgpu::GpuBuffer) -> webgpu::GpuBindGroupEntry<'a> {
    webgpu::GpuBindGroupEntry { binding: i, resource: webgpu::GpuBindingResource::GpuBufferBinding(webgpu::GpuBufferBinding { buffer: b, offset: Some(0), size: None }) }
}

fn bind(dev: &webgpu::GpuDevice, p: &Pipes, bufs: [&webgpu::GpuBuffer; 9]) -> webgpu::GpuBindGroup {
    let entries: Vec<webgpu::GpuBindGroupEntry> = bufs.iter().enumerate().map(|(i, b)| entry(i as u32, b)).collect();
    dev.create_bind_group(&webgpu::GpuBindGroupDescriptor { label: None, layout: &p.bgl, entries })
}

/// Pesos de uma camada: w no formato ONNX; a/b por canal; u = pesos já
/// transformados para o Winograd (criados na 1ª chamada que usa Winograd).
struct Lw { w: webgpu::GpuBuffer, a: webgpu::GpuBuffer, b: webgpu::GpuBuffer, nab: usize, bias: Vec<f32>, u: Option<webgpu::GpuBuffer>, u_ready: bool }

/// Despacha a convolução pelo caminho escolhido. Tudo num só envio à GPU.
fn run_conv(dev: &webgpu::GpuDevice, lw: &mut Lw, act: u32, c_out: u32, c_in: u32, h_in: u32, w_in: u32,
            kh: u32, kw: u32, stride: u32, padding: u32, groups: u32, input: &webgpu::GpuBuffer,
            res: Option<&webgpu::GpuBuffer>) -> webgpu::GpuBuffer {
    let groups = if groups == 0 { 1 } else { groups };
    if lw.nab < c_out as usize {
        // sem BN (ou conv puro): a = 1, b = bias (ou 0)
        let n = c_out as usize;
        let b = if lw.bias.len() == n { lw.bias.clone() } else { vec![0.0f32; n] };
        lw.a = sbuf(dev, &vec![1.0f32; n]);
        lw.b = sbuf(dev, &b);
        lw.nab = n;
    }
    let out_h = ((h_in + 2 * padding - kh) / stride) + 1;
    let out_w = ((w_in + 2 * padding - kw) / stride) + 1;
    let n_pix = out_h * out_w;
    let cout_pg = c_out / groups;
    let k_len = (c_in / groups) * kh * kw;
    let nt = (k_len + 15) / 16;
    let tiles2 = ((out_h + 1) / 2) * ((out_w + 1) / 2);
    let out = obuf(dev, (c_out * n_pix) as usize);

    let wino_bytes = 16u64 * (c_in.max(c_out) as u64) * (tiles2.max(c_in) as u64) * 4;
    let use_wino = kh == 3 && kw == 3 && stride == 1 && groups == 1 && c_in >= WINO_MIN_CIN
        && cout_pg >= TILED_MIN_COUT_PG && tiles2 >= WINO_MIN_TILES && wino_bytes <= MAX_BINDING_BYTES;
    // 11/12: F(4x4,3x3) se o GEMM sai mais barato que no F(2x2,3x3) (ver WINO4_RATIO).
    let tiles4 = ((out_h + 3) / 4) * ((out_w + 3) / 4);
    let cost2 = 16u64 * (((tiles2 + 63) / 64) as u64);
    let cost4 = 36u64 * (((tiles4 + 63) / 64) as u64);
    let wino4_bytes = 36u64 * (c_in.max(c_out) as u64) * (tiles4.max(c_in) as u64) * 4;
    let use_w4 = use_wino && cost4 * WINO4_RATIO_DEN < cost2 * WINO4_RATIO_NUM && wino4_bytes <= MAX_BINDING_BYTES;
    let (ne, tiles_h, tiles_w) = if use_w4 {
        (36u32, (out_h + 3) / 4, (out_w + 3) / 4)
    } else {
        (16u32, (out_h + 1) / 2, (out_w + 1) / 2)
    };
    let n_tiles = tiles_h * tiles_w;
    let wgs = ((n_pix + 63) / 64) * ((cout_pg + 63) / 64) * groups;
    let mut ksplit = 1u32;
    let mut ktper = nt;
    let target = split_target();
    if !use_wino && cout_pg >= TILED_MIN_COUT_PG && wgs < target && nt >= 2 * SPLIT_MIN_KT {
        let want = (target + wgs - 1) / wgs;
        ksplit = want.min(nt / SPLIT_MIN_KT).max(1);
        ktper = (nt + ksplit - 1) / ksplit;
        ksplit = (nt + ktper - 1) / ktper;
        if (ksplit as u64) * (c_out as u64) * (n_pix as u64) * 4 > MAX_BINDING_BYTES {
            ksplit = 1;
            ktper = nt;
        }
    }
    let pr = ubuf(dev, &[c_out, c_in, h_in, w_in, kh, kw, stride, padding, out_h, out_w, groups, act, ksplit, ktper, tiles_h, tiles_w]);

    if use_wino {
        scratch(&SCR6, dev, (ne * c_in * n_tiles) as usize);
        scratch(&SCR7, dev, (ne * c_out * n_tiles) as usize);
        if lw.u.is_none() {
            // 11/12: o tamanho de U depende do caminho (16 ou 36 blocos), fixo por camada
            lw.u = Some(obuf(dev, (ne * c_out * c_in) as usize));
        }
    }
    if ksplit > 1 {
        scratch(&SCR6, dev, (ksplit * c_out * n_pix) as usize);
    }
    with_pipes(dev, |p| SCR6.with(|s6| SCR7.with(|s7| {
        let s6 = s6.borrow();
        let s7 = s7.borrow();
        let b6: &webgpu::GpuBuffer = s6.as_ref().map(|(_, b)| b).unwrap_or(&p.dummy6);
        let b7: &webgpu::GpuBuffer = s7.as_ref().map(|(_, b)| b).unwrap_or(&p.dummy7);
        let b8: &webgpu::GpuBuffer = res.unwrap_or(&p.dummy8); // 11/12
        let enc = dev.create_command_encoder(None);
        {
            let c = enc.begin_compute_pass(None);
            let go = |pl: &webgpu::GpuComputePipeline, bg: &webgpu::GpuBindGroup, g: (u32, u32, u32)| {
                c.set_pipeline(pl);
                c.set_bind_group(0, Some(bg), None, None, None).unwrap();
                c.dispatch_workgroups(g.0, Some(g.1), Some(g.2));
            };
            if use_wino {
                let u = lw.u.as_ref().unwrap();
                let (pwt, pwin, pwout) = if use_w4 { (&p.wt4, &p.win4, &p.wout4) } else { (&p.wt, &p.win, &p.wout) };
                if !lw.u_ready {
                    let bg = bind(dev, p, [&pr, input, &lw.w, &lw.a, &lw.b, &out, b6, u, b8]);
                    go(pwt, &bg, cgrid(c_out * c_in));
                }
                let bg_in = bind(dev, p, [&pr, input, &lw.w, &lw.a, &lw.b, &out, b6, b7, b8]);
                go(pwin, &bg_in, cgrid(c_in * n_tiles));
                let bg_g = bind(dev, p, [&pr, input, u, &lw.a, &lw.b, &out, b6, b7, b8]);
                go(&p.wgemm, &bg_g, ((n_tiles + 63) / 64, (c_out + 63) / 64, ne));
                go(pwout, &bg_in, cgrid(c_out * n_tiles));
            } else if cout_pg < TILED_MIN_COUT_PG {
                let bg = bind(dev, p, [&pr, input, &lw.w, &lw.a, &lw.b, &out, &p.dummy6, &p.dummy7, b8]);
                go(&p.direct, &bg, ((out_w + 7) / 8, (out_h + 7) / 8, (c_out + 3) / 4));
            } else if ksplit > 1 {
                let bg = bind(dev, p, [&pr, input, &lw.w, &lw.a, &lw.b, &out, b6, &p.dummy7, b8]);
                go(&p.split, &bg, ((n_pix + 63) / 64, (cout_pg + 63) / 64, groups * ksplit));
                go(&p.reduce, &bg, cgrid(c_out * n_pix));
            } else {
                let bg = bind(dev, p, [&pr, input, &lw.w, &lw.a, &lw.b, &out, &p.dummy6, &p.dummy7, b8]);
                go(&p.main, &bg, ((n_pix + 63) / 64, (cout_pg + 63) / 64, groups));
            }
            c.end();
        }
        gc_submit(dev, enc.finish(None));
    })));
    if use_wino {
        lw.u_ready = true; // U (pesos do Winograd) calculado uma vez por camada
    }
    out
}


// ---- pesos por camada ---------------------------------------------------------
thread_local! { static WC: RefCell<HashMap<String, Box<Lw>>> = RefCell::new(HashMap::new()); }

/// Conv com BN (23/24/25): a = scale/sqrt(var+eps); b = beta - mean*a + bias*a.
/// Sem BN (scale vazio, ex. Conv+SiLU do YOLO): a = 1, b = bias (na 1ª chamada).
fn conv_load_bn(dev: &webgpu::GpuDevice, weight_id: String, epsilon: f32, weights: Vec<f32>, bias: Vec<f32>, scale: Vec<f32>, beta: Vec<f32>, mean: Vec<f32>, var: Vec<f32>) {
    let (a, b) = if scale.is_empty() {
        (vec![], vec![])
    } else {
        let n = scale.len();
        let mut a = Vec::with_capacity(n);
        let mut b = Vec::with_capacity(n);
        for co in 0..n {
            let ac = scale[co] / (var[co] + epsilon).sqrt();
            let bias_co = if bias.is_empty() { 0.0 } else { bias[co] };
            a.push(ac);
            b.push(beta[co] - mean[co] * ac + bias_co * ac);
        }
        (a, b)
    };
    let nab = a.len();
    let lw = Box::new(Lw { w: sbuf(dev, &weights), a: sbuf(dev, &a), b: sbuf(dev, &b), nab, bias, u: None, u_ready: false });
    WC.with(|c| c.borrow_mut().insert(weight_id, lw));
}

/// Conv puro (1): a = 1, b = bias (ou 0), criados na 1ª chamada.
fn conv_load_plain(dev: &webgpu::GpuDevice, weight_id: String, weights: Vec<f32>, bias: Vec<f32>) {
    let lw = Box::new(Lw { w: sbuf(dev, &weights), a: sbuf(dev, &[]), b: sbuf(dev, &[]), nab: 0, bias, u: None, u_ready: false });
    WC.with(|c| c.borrow_mut().insert(weight_id, lw));
}

fn conv_call(dev: &webgpu::GpuDevice, weight_id: &str, act: u32, c_out: u32, c_in: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32, groups: u32, input: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
    WC.with(|c| {
        let mut c = c.borrow_mut();
        let lw = c.get_mut(weight_id).unwrap_or_else(|| panic!("{}: {} sem load", KNAME, weight_id));
        run_conv(dev, lw, act, c_out, c_in, h_in, w_in, kh, kw, stride, padding, groups, input, None)
    })
}

/// 11/12: conv + resíduo (convbnsiluadd, act 3): out = silu(conv*a + b) + res.
#[allow(dead_code)]
fn conv_call_res(dev: &webgpu::GpuDevice, weight_id: &str, act: u32, c_out: u32, c_in: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32, groups: u32, input: &webgpu::GpuBuffer, res: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
    WC.with(|c| {
        let mut c = c.borrow_mut();
        let lw = c.get_mut(weight_id).unwrap_or_else(|| panic!("{}: {} sem load", KNAME, weight_id));
        run_conv(dev, lw, act, c_out, c_in, h_in, w_in, kh, kw, stride, padding, groups, input, Some(res))
    })
}
