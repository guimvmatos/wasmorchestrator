// ===== gpu_common/common.rs (08/12; 09/12 custo por passo) ==========================================
// Código comum a TODOS os kernels GPU (incluído com include! em cada crate;
// fonte única). O crate que inclui precisa ter `use wasi::webgpu::webgpu;`.
//
// Perfil da placa: o sys mede a placa uma vez (sys_test/calib_gpu.py, wgpu do
// Python, mesmo wgpu/Vulkan do runtime) e grava em sys_test/perfis_gpu.json; o
// grupo lê e chama set-device-profile em cada kernel GPU ao subir.
//   perfil[0] = versão do formato (1)
//   perfil[1] = workgroups (de 256 threads) que a placa executa ao mesmo tempo
//   perfil[2] = melhor tamanho de workgroup para operadores ponto a ponto
//   perfil[3] = melhor tamanho de workgroup para reduções
// Sem perfil: padrões portáveis (512 / 256 / 256), corretos em qualquer placa.

#[allow(dead_code)]
const PERFIL_WG_CONC: u32 = 512;
#[allow(dead_code)]
const PERFIL_WG_1D: u32 = 256;
#[allow(dead_code)]
const PERFIL_WG_RED: u32 = 256;

thread_local! {
    static PERFIL: std::cell::RefCell<[u32; 4]> = std::cell::RefCell::new([1, PERFIL_WG_CONC, PERFIL_WG_1D, PERFIL_WG_RED]);
    // 09/12: pipeline + layout do bind group 0 (antes o layout era pedido ao host a cada passo)
    static GC_PIPES: std::cell::RefCell<std::collections::HashMap<(String, u32), (webgpu::GpuComputePipeline, webgpu::GpuBindGroupLayout)>> = std::cell::RefCell::new(std::collections::HashMap::new());
    // 09/12: buffers de parâmetros por conteúdo. Os parâmetros de uma camada são
    // os mesmos em toda requisição: o buffer é criado na 1ª e reaproveitado
    // (antes: create + copy + unmap, 3 chamadas ao host, em todo passo).
    static GC_PARAMS: std::cell::RefCell<std::collections::HashMap<(u8, Vec<u32>), std::rc::Rc<webgpu::GpuBuffer>>> = std::cell::RefCell::new(std::collections::HashMap::new());
    // 09/12: fila do device (antes: dev.queue() a cada envio). Um device por grupo.
    static GC_QUEUE: std::cell::RefCell<Option<webgpu::GpuQueue>> = std::cell::RefCell::new(None);
}

/// Limite de entradas no cache de parâmetros (camadas × modelos; esvazia se passar).
#[allow(dead_code)]
const GC_PARAMS_MAX: usize = 8192;

/// Envia um command buffer pela fila do device (fila guardada na 1ª chamada).
#[allow(dead_code)]
fn gc_submit(dev: &webgpu::GpuDevice, cb: webgpu::GpuCommandBuffer) {
    GC_QUEUE.with(|q| {
        let mut q = q.borrow_mut();
        if q.is_none() {
            *q = Some(dev.queue());
        }
        q.as_ref().unwrap().submit(&[&cb]);
    });
}

#[allow(dead_code)]
fn gc_param(dev: &webgpu::GpuDevice, kind: u8, words: &[u32], usage: webgpu::GpuBufferUsage) -> std::rc::Rc<webgpu::GpuBuffer> {
    let key = (kind, words.to_vec());
    if let Some(b) = GC_PARAMS.with(|m| m.borrow().get(&key).cloned()) {
        return b;
    }
    let mut v = words.to_vec();
    if kind == 0 {
        while v.len() % 4 != 0 || v.is_empty() { v.push(0); }
    } else if v.is_empty() {
        v.push(0);
    }
    let bytes: &[u8] = bytemuck::cast_slice(&v);
    let b = dev.create_buffer(&webgpu::GpuBufferDescriptor {
        label: None, size: bytes.len() as u64, usage, mapped_at_creation: Some(true),
    });
    b.get_mapped_range_set_with_copy(bytes, None, None).unwrap();
    b.unmap().unwrap();
    let b = std::rc::Rc::new(b);
    GC_PARAMS.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() >= GC_PARAMS_MAX { m.clear(); }
        m.insert(key, std::rc::Rc::clone(&b));
    });
    b
}

#[allow(dead_code)]
fn wg_ok(v: u32, padrao: u32) -> u32 {
    match v { 32 | 64 | 128 | 256 => v, _ => padrao }
}

/// Grava o perfil (chamado pelo grupo uma vez). Valores fora do esperado viram o padrão.
#[allow(dead_code)]
fn perfil_set(p: &[u32]) {
    let g = |i: usize| p.get(i).copied().unwrap_or(0);
    PERFIL.with(|x| {
        let mut x = x.borrow_mut();
        x[1] = if g(1) == 0 { PERFIL_WG_CONC } else { g(1).max(8) };
        x[2] = wg_ok(g(2), PERFIL_WG_1D);
        x[3] = wg_ok(g(3), PERFIL_WG_RED);
    });
}
/// Workgroups que a placa executa ao mesmo tempo (alvo de divisão do trabalho).
#[allow(dead_code)]
fn wg_conc() -> u32 { PERFIL.with(|x| x.borrow()[1]) }
/// Tamanho de workgroup para operadores ponto a ponto.
#[allow(dead_code)]
fn wg_1d() -> u32 { PERFIL.with(|x| x.borrow()[2]) }
/// Tamanho de workgroup para reduções.
#[allow(dead_code)]
fn wg_red() -> u32 { PERFIL.with(|x| x.borrow()[3]) }

// ---- buffers ----------------------------------------------------------------
/// Parâmetros como uniform (em cache por conteúdo, ver GC_PARAMS).
#[allow(dead_code)]
fn ubuf(dev: &webgpu::GpuDevice, words: &[u32]) -> std::rc::Rc<webgpu::GpuBuffer> {
    gc_param(dev, 0, words, webgpu::GpuBufferUsage::UNIFORM | webgpu::GpuBufferUsage::COPY_DST)
}

/// Parâmetros como storage de u32 (sem regras de alinhamento de uniform; em cache por conteúdo).
#[allow(dead_code)]
fn pbuf(dev: &webgpu::GpuDevice, v: &[u32]) -> std::rc::Rc<webgpu::GpuBuffer> {
    gc_param(dev, 1, v, webgpu::GpuBufferUsage::STORAGE | webgpu::GpuBufferUsage::COPY_DST)
}

#[allow(dead_code)]
fn sbuf(dev: &webgpu::GpuDevice, data: &[f32]) -> webgpu::GpuBuffer {
    let src: &[f32] = if data.is_empty() { &[0.0f32] } else { data };
    let bytes: &[u8] = bytemuck::cast_slice(src);
    let b = dev.create_buffer(&webgpu::GpuBufferDescriptor {
        label: None, size: bytes.len() as u64,
        usage: webgpu::GpuBufferUsage::STORAGE | webgpu::GpuBufferUsage::COPY_DST,
        mapped_at_creation: Some(true),
    });
    b.get_mapped_range_set_with_copy(bytes, None, None).unwrap();
    b.unmap().unwrap();
    b
}

#[allow(dead_code)]
fn obuf(dev: &webgpu::GpuDevice, n: usize) -> webgpu::GpuBuffer {
    dev.create_buffer(&webgpu::GpuBufferDescriptor {
        label: None, size: (n.max(1) * 4) as u64,
        usage: webgpu::GpuBufferUsage::STORAGE | webgpu::GpuBufferUsage::COPY_SRC | webgpu::GpuBufferUsage::COPY_DST,
        mapped_at_creation: None,
    })
}

// ---- pipelines (layout automático; tamanho de workgroup por constante WG) ----
#[allow(dead_code)]
fn ensure_pipeline(dev: &webgpu::GpuDevice, name: &str, code: &str, entry: &str, wg: u32) {
    let key = (format!("{}:{}", name, entry), wg);
    if GC_PIPES.with(|m| m.borrow().contains_key(&key)) {
        return;
    }
    let m = dev.create_shader_module(&webgpu::GpuShaderModuleDescriptor { label: Some(name.to_string()), code: code.to_string(), compilation_hints: None });
    let constants = if wg > 0 {
        let c = webgpu::RecordGpuPipelineConstantValue::new();
        c.add("WG", wg as f64);
        Some(c)
    } else {
        None
    };
    let pl = dev.create_compute_pipeline(webgpu::GpuComputePipelineDescriptor {
        label: Some(key.0.clone()),
        layout: webgpu::GpuLayoutMode::Auto,
        compute: webgpu::GpuProgrammableStage { module: &m, entry_point: Some(entry.to_string()), constants },
    });
    let bgl = pl.get_bind_group_layout(0);
    GC_PIPES.with(|m| m.borrow_mut().insert(key, (pl, bgl)));
}

/// Um passo de GPU: shader (nome + código), entrada, WG (0 = sem constante),
/// buffers nos bindings 0..n e grade.
#[allow(dead_code)]
struct Step<'a> {
    name: &'a str,
    code: &'a str,
    entry: &'a str,
    wg: u32,
    bufs: Vec<&'a webgpu::GpuBuffer>,
    grid: (u32, u32, u32),
}

/// Grava os passos num só envio à GPU (dentro desta chamada de kernel).
#[allow(dead_code)]
fn run(dev: &webgpu::GpuDevice, steps: &[Step]) {
    for s in steps {
        ensure_pipeline(dev, s.name, s.code, s.entry, s.wg);
    }
    GC_PIPES.with(|m| {
        let m = m.borrow();
        let pls: Vec<&(webgpu::GpuComputePipeline, webgpu::GpuBindGroupLayout)> = steps.iter().map(|s| m.get(&(format!("{}:{}", s.name, s.entry), s.wg)).unwrap()).collect();
        let bgs: Vec<webgpu::GpuBindGroup> = steps.iter().zip(pls.iter()).map(|(s, pl)| {
            let layout = &pl.1;
            let entries: Vec<webgpu::GpuBindGroupEntry> = s.bufs.iter().enumerate().map(|(i, b)| webgpu::GpuBindGroupEntry {
                binding: i as u32,
                resource: webgpu::GpuBindingResource::GpuBufferBinding(webgpu::GpuBufferBinding { buffer: b, offset: Some(0), size: None }),
            }).collect();
            dev.create_bind_group(&webgpu::GpuBindGroupDescriptor { label: None, layout, entries })
        }).collect();
        let enc = dev.create_command_encoder(None);
        {
            let c = enc.begin_compute_pass(None);
            for ((s, pl), bg) in steps.iter().zip(pls.iter()).zip(bgs.iter()) {
                c.set_pipeline(&pl.0);
                c.set_bind_group(0, Some(bg), None, None, None).unwrap();
                c.dispatch_workgroups(s.grid.0, Some(s.grid.1), Some(s.grid.2));
            }
            c.end();
        }
        gc_submit(dev, enc.finish(None));
    })
}

/// Atalho: um passo.
#[allow(dead_code)]
fn run1(dev: &webgpu::GpuDevice, name: &str, code: &str, entry: &str, wg: u32, bufs: &[&webgpu::GpuBuffer], grid: (u32, u32, u32)) {
    run(dev, &[Step { name, code, entry, wg, bufs: bufs.to_vec(), grid }]);
}

/// Grade 1-D para n itens em workgroups de `wg` threads (dobra em 2-D acima de 65535).
#[allow(dead_code)]
fn grid1(n: usize, wg: u32) -> (u32, u32, u32) {
    let w = wg.max(1) as usize;
    let groups = ((n + w - 1) / w).max(1) as u32;
    let gx = groups.min(65535);
    (gx, (groups + gx - 1) / gx, 1)
}
