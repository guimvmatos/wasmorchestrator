use std::collections::{HashMap, VecDeque};
use std::env;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::time::Instant;
use std::cell::RefCell;
use std::sync::Arc;
use std::rc::Rc;
use serde::Deserialize;

// 04/11 (otimização A3): prints por passo/payload desligados. Para depurar,
// troque VERBOSE para true e recompile o grupo. Erros e [AVISO] continuam
// sempre ligados (println!/eprintln! normais).
const VERBOSE: bool = false;
macro_rules! vprintln {
    ($($t:tt)*) => { if VERBOSE { println!($($t)*); } };
}

// 04/11 (otimização A2): log em memória, gravado uma vez por conexão, num
// arquivo por grupo (receiver_logs_<porta>.jsonl). Antes cada passo abria,
// escrevia e fechava o receiver_logs.jsonl, e grupos do mesmo nó misturavam
// linhas no mesmo arquivo. Mesmos campos de antes.
thread_local! {
    static LOG_PATH: RefCell<String> = RefCell::new(String::from("receiver_logs.jsonl"));
    static LOG_BUF: RefCell<Vec<String>> = RefCell::new(Vec::new());
}

// 01/12: rastreio. Toda linha do log leva o model_id cru da requisição
// (versão<<16 | prioridade<<8 | modelo), a versão, a chave de rota, o nó
// (ip:porta pública deste grupo) e se a versão carimbada faltou no histórico.
thread_local! {
    static TRACE_MID: std::cell::Cell<u32> = std::cell::Cell::new(0);
    static TRACE_MISS: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

fn log_push(line: String) {
    if LOG_OFF.with(|c| c.get()) {
        return; // 07/12: arquivo log_off
    }
    let line = match serde_json::from_str::<serde_json::Value>(&line) {
        Ok(serde_json::Value::Object(mut o)) => {
            let mid = TRACE_MID.with(|c| c.get());
            o.insert("mid".to_string(), serde_json::json!(mid));
            o.insert("ver".to_string(), serde_json::json!(mid >> 16));
            o.insert("key".to_string(), serde_json::json!(mid & 0xFFFF));
            o.insert("node".to_string(), serde_json::json!(SELF_ADDR.with(|a| a.borrow().clone())));
            o.insert("ver_miss".to_string(), serde_json::json!(TRACE_MISS.with(|c| c.get())));
            serde_json::Value::Object(o).to_string()
        }
        _ => line,
    };
    LOG_BUF.with(|b| b.borrow_mut().push(line));
}

fn flush_logs() {
    prof_flush(); // 07/12
    let lines: Vec<String> = LOG_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    if lines.is_empty() {
        return;
    }
    let mut out = String::with_capacity(lines.iter().map(|l| l.len() + 1).sum());
    for l in &lines {
        out.push_str(l);
        out.push(10u8 as char);
    }
    let path = LOG_PATH.with(|p| p.borrow().clone());
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = file.write_all(out.as_bytes());
    }
}

// 08/12: quadro binário WOF2, sem msgpack. Tudo little-endian:
//   "WOF2" | request u32 | model_id u32 | passo atual u32 | passo de origem u32
//   | tamanho reply_to u16 | tamanho kernels u16 | reply_to | kernels | tensor f32...
// O enquadramento externo (u32 BE com o tamanho do payload) não muda. O campo
// `output` do record não vai mais no quadro (ninguém o lia; a saída é o tensor).
const WIRE_MAGIC: &[u8; 4] = b"WOF2";
const WIRE_HDR: usize = 24;

// Record com os mesmos campos do `data` dos .wit, para grupos sem kernel de CPU
// (aí não existe Data gerado pelos bindings). Sem serde desde 08/12.
#[allow(dead_code)]
#[derive(Clone, Debug)]
struct WireMeta {
    input: Vec<f32>,
    output: Vec<f32>,
    reply_to: String,
    kernels: Vec<u8>,
    current_kernel: u32,
    request: u32,
    from_step: u32,
    model_id: u32,
}

fn encode_frame(meta: &WitData, tensor: &[f32]) -> Vec<u8> {
    let rt = meta.reply_to.as_bytes();
    let raw: &[u8] = unsafe { std::slice::from_raw_parts(tensor.as_ptr() as *const u8, tensor.len() * 4) };
    let mut out = Vec::with_capacity(WIRE_HDR + rt.len() + meta.kernels.len() + raw.len());
    out.extend_from_slice(WIRE_MAGIC);
    out.extend_from_slice(&meta.request.to_le_bytes());
    out.extend_from_slice(&meta.model_id.to_le_bytes());
    out.extend_from_slice(&meta.current_kernel.to_le_bytes());
    out.extend_from_slice(&meta.from_step.to_le_bytes());
    out.extend_from_slice(&(rt.len() as u16).to_le_bytes());
    out.extend_from_slice(&(meta.kernels.len() as u16).to_le_bytes());
    out.extend_from_slice(rt);
    out.extend_from_slice(&meta.kernels);
    out.extend_from_slice(raw);
    out
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn decode_frame(buf: &[u8]) -> WitData {
    assert!(buf.len() >= WIRE_HDR && &buf[0..4] == WIRE_MAGIC, "quadro sem o cabeçalho WOF2");
    let rl = u16::from_le_bytes([buf[20], buf[21]]) as usize;
    let kl = u16::from_le_bytes([buf[22], buf[23]]) as usize;
    let p = WIRE_HDR + rl + kl;
    let raw = &buf[p..];
    assert!(raw.len() % 4 == 0, "tensor com {} bytes, não é múltiplo de 4", raw.len());
    let n = raw.len() / 4;
    let mut v = vec![0.0f32; n];
    unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), v.as_mut_ptr() as *mut u8, n * 4) };
    WitData {
        input: v,
        output: vec![],
        reply_to: String::from_utf8_lossy(&buf[WIRE_HDR..WIRE_HDR + rl]).into_owned(),
        kernels: buf[WIRE_HDR + rl..p].to_vec(),
        current_kernel: rd_u32(buf, 12),
        request: rd_u32(buf, 4),
        from_step: rd_u32(buf, 16),
        model_id: rd_u32(buf, 8),
    }
}

/// Grava o log pendente ao sair de handle_client, inclusive em erro (`?`).
struct LogFlushGuard;
impl Drop for LogFlushGuard {
    fn drop(&mut self) {
        flush_logs();
    }
}

/// 04/11 (otimização A1): lê um JSON inteiro de uma vez. serde_json::from_reader
/// sobre File sem buffer faz uma chamada WASI por byte.
fn read_json_file<T: serde::de::DeserializeOwned>(path: &str) -> Result<T, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{:?}", e))?;
    serde_json::from_str(&text).map_err(|e| format!("{:?}", e))
}

const LOCAL_KERNELS: &[u8] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26];
thread_local! {
    static GPU_W_LOADED: RefCell<std::collections::HashSet<String>> = RefCell::new(std::collections::HashSet::new());
}
thread_local! {
    // Controla quais weight_id (= weight_path) já foram enviados
    // ao kernel GPU via gemm_load_weights neste processo. Evita
    // reenviar o Vec<f32> inteiro pela fronteira WIT em chamadas
    // repetidas da mesma camada.
    static GEMM_GPU_LOADED: RefCell<std::collections::HashSet<String>> = RefCell::new(std::collections::HashSet::new());
}

type WitData = bindings::planner::reluworld::plan::Data;

const LANE_KERNELS: &[u8] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26];

// ===== 10/11 (4c): via residente na GPU =====================================
// Um device por GRUPO (antes: um por kernel). Os kernels GPU recebem o device
// (borrow) e o tensor de entrada como handle de buffer da GPU, e devolvem a
// saída como handle. O dado só desce para a CPU quando o próximo passo é de
// CPU, vai para a rede ou é a saída final. Arquivo `gpu_resident_off` no
// diretório do sys: baixa depois de TODO passo (comportamento antigo, para
// medir antes × depois sem recompilar).
use bindings::wasi::webgpu::webgpu;
use bindings::wasi_gfx_runtime::wasi_webgpu::sync_io;

#[derive(Clone)]
struct GpuT {
    buf: Rc<webgpu::GpuBuffer>,
    len: usize,
}

thread_local! {
    static GROUP_DEV: RefCell<Option<Rc<webgpu::GpuDevice>>> = RefCell::new(None);
    // (request, passo produtor) -> (tensor, consumidores que ainda faltam)
    // (request, produtor, consumidor) -> tensores (FIFO)
    static GPU_REG: RefCell<HashMap<(u32, u32, u32), VecDeque<GpuT>>> = RefCell::new(HashMap::new());
    // (request, passo do Add) -> 1º ramo
    static GPU_ADD_JOIN: RefCell<HashMap<(u32, u32), GpuT>> = RefCell::new(HashMap::new());
}

fn group_device() -> Rc<webgpu::GpuDevice> {
    GROUP_DEV.with(|d| {
        if d.borrow().is_none() {
            let gpu = webgpu::get_gpu();
            let opts = webgpu::GpuRequestAdapterOptions {
                feature_level: None,
                power_preference: Some(webgpu::GpuPowerPreference::HighPerformance),
                force_fallback_adapter: None,
                xr_compatible: None,
            };
            let adapter = wit_bindgen::block_on(gpu.request_adapter(Some(opts))).expect("sem adapter de GPU");
            let info = adapter.info();
            GPU_KEY.with(|k| *k.borrow_mut() = format!("{}:{}", info.vendor(), info.device()));
            eprintln!("[GPU4C] device do grupo: vendor='{}' device='{}'", info.vendor(), info.device());
            // limites altos para as FC grandes (VGG), como o gemm_gpu já fazia
            let limits = adapter.limits();
            let rl = webgpu::RecordOptionGpuSize64::new();
            rl.add("maxStorageBufferBindingSize", Some(limits.max_storage_buffer_binding_size()));
            rl.add("maxBufferSize", Some(limits.max_buffer_size()));
            // 07/12: marcas de tempo da GPU para a medição detalhada, se o adaptador tiver
            let ts_ok = adapter.features().has("timestamp-query");
            GPU_TS_OK.with(|c| c.set(ts_ok));
            eprintln!("[GPU4C] timestamp-query: {}", ts_ok);
            let desc = webgpu::GpuDeviceDescriptor {
                required_features: if ts_ok { Some(vec![webgpu::GpuFeatureName::TimestampQuery]) } else { None },
                required_limits: Some(rl),
                default_queue: None,
                label: Some("grupo".to_string()),
            };
            let dev = wit_bindgen::block_on(adapter.request_device(Some(desc))).expect("request_device falhou");
            *d.borrow_mut() = Some(Rc::new(dev));
        }
        Rc::clone(d.borrow().as_ref().unwrap())
    })
}

fn gpu_resident_off() -> bool {
    std::path::Path::new("gpu_resident_off").exists()
}

// 09/12: buffers de entrada reaproveitados por tamanho (a imagem de cada
// requisição é nova e é escrita na fila; só o espaço na GPU é reaproveitado).
// Reusa só se ninguém mais segura o buffer (Rc com 1 dono).
thread_local! {
    static GPU_UPBUF: RefCell<HashMap<usize, Rc<webgpu::GpuBuffer>>> = RefCell::new(HashMap::new());
}

fn gpu_upload(dev: &webgpu::GpuDevice, data: &[f32]) -> GpuT {
    let n = data.len().max(1);
    let reuse = GPU_UPBUF.with(|m| m.borrow().get(&n).filter(|b| Rc::strong_count(b) == 1).cloned());
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    if let Some(b) = reuse {
        if !data.is_empty() {
            dev.queue().write_buffer_with_copy(&b, 0, bytes, None, None).unwrap();
        }
        return GpuT { buf: b, len: data.len() };
    }
    let b = dev.create_buffer(&webgpu::GpuBufferDescriptor {
        label: None,
        size: (n * 4) as u64,
        usage: webgpu::GpuBufferUsage::STORAGE | webgpu::GpuBufferUsage::COPY_SRC | webgpu::GpuBufferUsage::COPY_DST,
        mapped_at_creation: Some(true),
    });
    if !data.is_empty() {
        b.get_mapped_range_set_with_copy(bytes, None, None).unwrap();
    }
    b.unmap().unwrap();
    let b = Rc::new(b);
    if n >= 4096 {
        GPU_UPBUF.with(|m| { m.borrow_mut().insert(n, Rc::clone(&b)); });
    }
    GpuT { buf: b, len: data.len() }
}

fn gpu_download(dev: &webgpu::GpuDevice, t: &GpuT) -> Vec<f32> {
    // 10/11 (4c, parte 2): um staging só, reaproveitado (antes: um novo por
    // download). O map_and_read_sync já desmapeia antes de voltar.
    let nbytes = (t.len.max(1) * 4) as u64;
    let bytes = GPU_STG.with(|s| {
        let mut s = s.borrow_mut();
        if s.as_ref().map(|(sz, _)| *sz < nbytes).unwrap_or(true) {
            let b = dev.create_buffer(&webgpu::GpuBufferDescriptor {
                label: Some("staging".to_string()),
                size: nbytes,
                usage: webgpu::GpuBufferUsage::MAP_READ | webgpu::GpuBufferUsage::COPY_DST,
                mapped_at_creation: None,
            });
            *s = Some((nbytes, b));
        }
        let stg = &s.as_ref().unwrap().1;
        let enc = dev.create_command_encoder(None);
        enc.copy_buffer_to_buffer(&t.buf, Some(0), stg, Some(0), Some(nbytes));
        dev.queue().submit(&[&enc.finish(None)]);
        sync_io::map_and_read_sync(stg, webgpu::GpuMapMode::READ, Some(0), Some(nbytes))
            .expect("map_and_read_sync falhou")
    });
    let mut v = vec![0.0f32; t.len];
    let k = (t.len * 4).min(bytes.len());
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr() as *mut u8, k) };
    v
}

fn gpu_reg_take(request: u32, producer: u32, consumer: u32) -> Option<GpuT> {
    GPU_REG.with(|r| {
        let mut r = r.borrow_mut();
        let key = (request, producer, consumer);
        let q = r.get_mut(&key)?;
        let out = q.pop_front();
        if q.is_empty() {
            r.remove(&key);
        }
        out
    })
}

/// O passo `step` deste modelo vai pela via residente aqui?
fn lane_eligible(graph: &ModelGraph, routing: &RoutingTable, model_id: u32, step: u32) -> bool {
    let Some(node) = graph.steps.iter().find(|s| s.step == step) else { return false };
    if !LANE_KERNELS.contains(&node.kernel_type) || !LOCAL_KERNELS.contains(&node.kernel_type) {
        return false;
    }
    if node.kernel_type == 14 && node.params.input_order.iter().any(|e| e.is_const) {
        return false; // Concat com constante: CPU (que também não suporta)
    }
    step_route_dest(routing, model_id, step).is_none()
}

// ===== 10/11 (4c, parte 2) =====
use bindings::planner::opsgpuworld::plan as opsgpu;

thread_local! {
    // (request, passo do join) -> passo de origem -> ramos (FIFO: o mesmo
    // produtor pode mandar 2 fatias para o mesmo consumidor, ex. Split->Concat)
    static GPU_JOIN: RefCell<HashMap<(u32, u32), HashMap<u32, VecDeque<GpuT>>>> = RefCell::new(HashMap::new());
    // constantes (const_path) já na GPU
    static GPU_CONST: RefCell<HashMap<String, GpuT>> = RefCell::new(HashMap::new());
    // buffer de leitura reaproveitado entre downloads (cresce até o maior tensor)
    static GPU_STG: RefCell<Option<(u64, webgpu::GpuBuffer)>> = RefCell::new(None);
}

fn gpu_reg_put(request: u32, producer: u32, consumer: u32, t: GpuT) {
    GPU_REG.with(|r| r.borrow_mut().entry((request, producer, consumer)).or_insert_with(VecDeque::new).push_back(t));
}

fn gpu_alloc(dev: &webgpu::GpuDevice, n: usize) -> GpuT {
    let b = dev.create_buffer(&webgpu::GpuBufferDescriptor {
        label: None,
        size: (n.max(1) * 4) as u64,
        usage: webgpu::GpuBufferUsage::STORAGE | webgpu::GpuBufferUsage::COPY_SRC | webgpu::GpuBufferUsage::COPY_DST,
        mapped_at_creation: None,
    });
    GpuT { buf: Rc::new(b), len: n }
}

fn gpu_const(dev: &webgpu::GpuDevice, path: &str) -> GpuT {
    if let Some(t) = GPU_CONST.with(|c| c.borrow().get(path).cloned()) {
        return t;
    }
    let v = load_weights_file_cached(path);
    let t = gpu_upload(dev, v.as_slice());
    GPU_CONST.with(|c| c.borrow_mut().insert(path.to_string(), t.clone()));
    t
}

/// out[i] = a[i] op b[i % len_b] (0 add, 1 sub, 2 mul, 3 div), len = len_a
fn gpu_binop(dev: &webgpu::GpuDevice, op: u32, a: &GpuT, b: &GpuT) -> GpuT {
    let r = opsgpu::binop_r(dev, op, a.len as u32, b.len as u32, &a.buf, &b.buf);
    GpuT { buf: Rc::new(r), len: a.len }
}

fn gpu_join_put(request: u32, step: u32, origin: u32, t: GpuT) {
    GPU_JOIN.with(|j| j.borrow_mut().entry((request, step)).or_insert_with(HashMap::new)
        .entry(origin).or_insert_with(VecDeque::new).push_back(t));
}

fn gpu_join_has(request: u32, step: u32, origin: u32) -> bool {
    GPU_JOIN.with(|j| j.borrow().get(&(request, step)).and_then(|m| m.get(&origin)).map(|q| !q.is_empty()).unwrap_or(false))
}

fn gpu_join_count(request: u32, step: u32) -> usize {
    GPU_JOIN.with(|j| j.borrow().get(&(request, step)).map(|m| m.values().map(|q| q.len()).sum()).unwrap_or(0))
}

fn gpu_join_take(request: u32, step: u32, origin: u32) -> Option<GpuT> {
    GPU_JOIN.with(|j| j.borrow_mut().get_mut(&(request, step)).and_then(|m| m.get_mut(&origin)).and_then(|q| q.pop_front()))
}

/// Junção por ordem de chegada (Mul tensor x tensor, igual ao braço de CPU).
fn gpu_join_take_any(request: u32, step: u32) -> Option<GpuT> {
    GPU_JOIN.with(|j| {
        let mut j = j.borrow_mut();
        let m = j.get_mut(&(request, step))?;
        let t = m.values_mut().find(|q| !q.is_empty()).and_then(|q| q.pop_front());
        if m.values().all(|q| q.is_empty()) {
            j.remove(&(request, step));
        }
        t
    })
}

fn gpu_join_clear(request: u32, step: u32) {
    GPU_JOIN.with(|j| j.borrow_mut().remove(&(request, step)));
}

/// Junção por lhs_step/rhs_step (MatMul, Sub, Div): devolve (a, b) quando os
/// dois ramos chegaram.
fn gpu_join_pair(request: u32, step: u32, origin: u32, inp: &GpuT, lhs: u32, rhs: u32) -> Option<(GpuT, GpuT)> {
    gpu_join_put(request, step, origin, inp.clone());
    if gpu_join_has(request, step, lhs) && gpu_join_has(request, step, rhs) {
        let a = gpu_join_take(request, step, lhs).unwrap();
        let b = gpu_join_take(request, step, rhs).unwrap();
        gpu_join_clear(request, step);
        Some((a, b))
    } else {
        None
    }
}

fn shape_u32(v: &[i64]) -> Vec<u32> {
    v.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect()
}

// ===== 08/12: perfil da placa =====
// O sys mede cada placa uma vez (sys_test/calib_gpu.py, wgpu do Python = mesmo
// wgpu/Vulkan do runtime) e grava em perfis_gpu.json, com a chave
// "<id do fabricante>:<id do modelo>" (os mesmos números que o WebGPU entrega
// aqui). O grupo só lê e entrega o perfil a todos os kernels GPU ao subir.
thread_local! {
    static GPU_KEY: RefCell<String> = RefCell::new(String::new());
}

/// [versão, workgroups ao mesmo tempo, workgroup ponto a ponto, workgroup redução]
fn gpu_perfil() -> Vec<u32> {
    let _ = group_device(); // garante a placa escolhida (e a chave)
    let key = GPU_KEY.with(|k| k.borrow().clone());
    let txt = std::fs::read_to_string("perfis_gpu.json").unwrap_or_default();
    let v: serde_json::Value = serde_json::from_str(&txt).unwrap_or(serde_json::Value::Null);
    match v.get(&key) {
        Some(p) => {
            let g = |n: &str| p.get(n).and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let perfil = vec![1, g("wg_concorrentes"), g("wg_1d"), g("wg_reducao")];
            eprintln!("[PERFIL] placa {} ({}): wg_concorrentes={} wg_1d={} wg_reducao={}",
                key, p.get("nome").and_then(|x| x.as_str()).unwrap_or("?"), perfil[1], perfil[2], perfil[3]);
            perfil
        }
        None => {
            eprintln!("[PERFIL] placa {} sem perfil em perfis_gpu.json: kernels usam os padrões portáveis", key);
            vec![1, 0, 0, 0]
        }
    }
}

fn gpu_boot_perfil() {
    let perfil = gpu_perfil();
    bindings::planner::convworld::plan::set_device_profile(&perfil);
    bindings::planner::bnworld::plan::set_device_profile(&perfil);
    bindings::planner::maxpoolworld::plan::set_device_profile(&perfil);
    bindings::planner::gapworld::plan::set_device_profile(&perfil);
    bindings::planner::gemmworld::plan::set_device_profile(&perfil);
    bindings::planner::convbnworld::plan::set_device_profile(&perfil);
    bindings::planner::convbnreluworld::plan::set_device_profile(&perfil);
    bindings::planner::convbnsiluworld::plan::set_device_profile(&perfil);
    bindings::planner::opsgpuworld::plan::set_device_profile(&perfil);

}

/// Tipo do passo vai pela via residente aqui, ignorando a rota (passo recebido pela rede).
fn lane_kind_ok(graph: &ModelGraph, step: u32) -> bool {
    let Some(node) = graph.steps.iter().find(|s| s.step == step) else { return false };
    if !LANE_KERNELS.contains(&node.kernel_type) || !LOCAL_KERNELS.contains(&node.kernel_type) {
        return false;
    }
    !(node.kernel_type == 14 && node.params.input_order.iter().any(|e| e.is_const))
}

const GPU_TS_CAP: u32 = 4096;

thread_local! {
    static GPU_TS_OK: std::cell::Cell<bool> = std::cell::Cell::new(false);
    static GPU_TS_N: std::cell::Cell<u32> = std::cell::Cell::new(0);
    // (conjunto de marcas, buffer de resolução, buffer de leitura)
    static GPU_TS: RefCell<Option<(webgpu::GpuQuerySet, webgpu::GpuBuffer, webgpu::GpuBuffer)>> = RefCell::new(None);
}

/// Grava o relógio da GPU na fila (passada vazia). Devolve índice+1 (0 = sem marca).
fn gpu_ts_mark(dev: &webgpu::GpuDevice) -> u32 {
    if !prof_on() || !GPU_TS_OK.with(|c| c.get()) {
        return 0;
    }
    let i = GPU_TS_N.with(|c| c.get());
    if i >= GPU_TS_CAP {
        return 0;
    }
    let ok = GPU_TS.with(|t| {
        let mut t = t.borrow_mut();
        if t.is_none() {
            let qs = match dev.create_query_set(&webgpu::GpuQuerySetDescriptor {
                type_: webgpu::GpuQueryType::Timestamp,
                count: GPU_TS_CAP,
                label: Some("prof".to_string()),
            }) {
                Ok(q) => q,
                Err(_) => {
                    GPU_TS_OK.with(|c| c.set(false));
                    return false;
                }
            };
            let res = dev.create_buffer(&webgpu::GpuBufferDescriptor {
                label: Some("prof-resolve".to_string()),
                size: (GPU_TS_CAP as u64) * 8,
                usage: webgpu::GpuBufferUsage::QUERY_RESOLVE | webgpu::GpuBufferUsage::COPY_SRC,
                mapped_at_creation: None,
            });
            let stg = dev.create_buffer(&webgpu::GpuBufferDescriptor {
                label: Some("prof-read".to_string()),
                size: (GPU_TS_CAP as u64) * 8,
                usage: webgpu::GpuBufferUsage::MAP_READ | webgpu::GpuBufferUsage::COPY_DST,
                mapped_at_creation: None,
            });
            *t = Some((qs, res, stg));
            PROF_TS_HOOK.with(|h| h.set(Some(gpu_ts_read)));
        }
        let (qs, _, _) = t.as_ref().unwrap();
        let enc = dev.create_command_encoder(None);
        {
            let pass = enc.begin_compute_pass(Some(&webgpu::GpuComputePassDescriptor {
                timestamp_writes: Some(webgpu::GpuComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(i),
                    end_of_pass_write_index: None,
                }),
                label: None,
            }));
            pass.end();
        }
        dev.queue().submit(&[&enc.finish(None)]);
        true
    });
    if !ok {
        return 0;
    }
    GPU_TS_N.with(|c| c.set(i + 1));
    i + 1
}

/// Lê as marcas desta conexão (resolve + cópia + map) e zera o contador.
fn gpu_ts_read() -> Vec<u64> {
    let n = GPU_TS_N.with(|c| c.replace(0));
    if n == 0 {
        return Vec::new();
    }
    let dev = group_device();
    GPU_TS.with(|t| {
        let t = t.borrow();
        let Some((qs, res, stg)) = t.as_ref() else { return Vec::new() };
        let bytes = (n as u64) * 8;
        let enc = dev.create_command_encoder(None);
        enc.resolve_query_set(qs, 0, n, res, 0);
        enc.copy_buffer_to_buffer(res, Some(0), stg, Some(0), Some(bytes));
        dev.queue().submit(&[&enc.finish(None)]);
        match sync_io::map_and_read_sync(stg, webgpu::GpuMapMode::READ, Some(0), Some(bytes)) {
            Ok(b) => b.chunks_exact(8).map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect(),
            Err(_) => Vec::new(),
        }
    })
}


// ===== 07/12: perfil por etapa =====
const PROF_REQ_HDR: &str = "req,model,port,t_conn,t_hdr,t_read,t_dec,bytes_in,t_steps_end,rep_bytes,rep_ser_us,rep_conn_us,rep_write_us,final,t_end";
const PROF_STEP_HDR: &str = "req,step,ktype,disp,t_start,dur_us,in_elems,out_elems,w_us,w_elems,call_us,kcomp_ns,abi_back_in,abi_back_out,up_us,sync_us,down_us,net_bytes,net_ser_us,net_conn_us,net_write_us,net_ack_us,net_route_us,gpu_ns,gap_ns";

#[derive(Default, Clone, Copy)]
struct ProfAcc {
    w_us: u64,
    w_elems: u64,
    call_us: u64,
    kcomp_ns: u64,
    abi_back_in: u64,
    abi_back_out: u64,
    up_us: u64,
    sync_us: u64,
    down_us: u64,
}

thread_local! {
    static PROF_ON: std::cell::Cell<bool> = std::cell::Cell::new(false);
    static LOG_OFF: std::cell::Cell<bool> = std::cell::Cell::new(false);
    static PROF_T_CONN: std::cell::Cell<u64> = std::cell::Cell::new(0);
    static PROF_PORT: RefCell<String> = RefCell::new(String::new());
    static PROF_ACC: std::cell::Cell<ProfAcc> = std::cell::Cell::new(ProfAcc::default());
    static PROF_CALL_T0: std::cell::Cell<Option<Instant>> = std::cell::Cell::new(None);
    static PROF_REQ: RefCell<Vec<[u64; 15]>> = RefCell::new(Vec::new());
    static PROF_STEP: RefCell<Vec<[u64; 25]>> = RefCell::new(Vec::new());
    // marcas de tempo da GPU (via de GPU): devolve os valores das marcas desta conexão
    static PROF_TS_HOOK: std::cell::Cell<Option<fn() -> Vec<u64>>> = std::cell::Cell::new(None);
}

fn prof_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_micros() as u64).unwrap_or(0)
}

fn prof_on() -> bool {
    PROF_ON.with(|c| c.get())
}

fn prof_conn_begin() {
    PROF_ON.with(|c| c.set(std::path::Path::new("prof_on").exists()));
    LOG_OFF.with(|c| c.set(std::path::Path::new("log_off").exists()));
    PROF_T_CONN.with(|c| c.set(prof_now()));
}

fn prof_step_begin() {
    if prof_on() {
        PROF_ACC.with(|c| c.set(ProfAcc::default()));
    }
}

fn prof_acc(f: impl FnOnce(&mut ProfAcc)) {
    if prof_on() {
        PROF_ACC.with(|c| {
            let mut a = c.get();
            f(&mut a);
            c.set(a);
        });
    }
}

fn prof_w(us: u64, elems: u64) {
    prof_acc(|a| { a.w_us += us; a.w_elems += elems; });
}

fn prof_call_t0() {
    if prof_on() {
        PROF_CALL_T0.with(|c| c.set(Some(Instant::now())));
    }
}

/// Fim da chamada ao kernel de CPU. `kern` = 8 bytes (u64 LE) com o tempo de
/// cálculo medido dentro do kernel (ns); in/out = tamanhos devolvidos pelo ABI.
fn prof_call_end(kern: &[u8], back_in: usize, back_out: usize) {
    if !prof_on() {
        return;
    }
    let us = PROF_CALL_T0.with(|c| c.take()).map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
    let ns = if kern.len() == 8 {
        u64::from_le_bytes([kern[0], kern[1], kern[2], kern[3], kern[4], kern[5], kern[6], kern[7]])
    } else {
        0
    };
    prof_acc(|a| { a.call_us += us; a.kcomp_ns += ns; a.abi_back_in += back_in as u64; a.abi_back_out += back_out as u64; });
}

fn prof_add_up(us: u64) { prof_acc(|a| a.up_us += us); }
fn prof_add_sync(us: u64) { prof_acc(|a| a.sync_us += us); }
fn prof_add_down(us: u64) { prof_acc(|a| a.down_us += us); }

/// disp: 1 CPU, 2 GPU, 3 rede, 4 split na GPU. net = bytes, serializa, connect, write, ack, rota.
fn prof_step_push(req: u32, step: u32, ktype: u8, disp: u64, t_start: u64, dur_us: u64, in_elems: usize, out_elems: usize, net: [u64; 6]) {
    if !prof_on() {
        return;
    }
    let a = PROF_ACC.with(|c| c.get());
    let row = [req as u64, step as u64, ktype as u64, disp, t_start, dur_us, in_elems as u64, out_elems as u64,
        a.w_us, a.w_elems, a.call_us, a.kcomp_ns, a.abi_back_in, a.abi_back_out, a.up_us, a.sync_us, a.down_us,
        net[0], net[1], net[2], net[3], net[4], net[5], 0, 0];
    PROF_STEP.with(|v| v.borrow_mut().push(row));
}

/// Download feito depois de registrar o passo (saída final ou próximo passo na CPU).
fn prof_last_down(us: u64) {
    if !prof_on() {
        return;
    }
    PROF_STEP.with(|v| {
        if let Some(r) = v.borrow_mut().last_mut() {
            r[16] += us;
            r[5] += us;
        }
    });
}

/// Liga o último passo registrado às marcas da GPU de antes e depois dele (índice+1; 0 = sem marca).
fn prof_ts_attach(before: u32, after: u32) {
    if !prof_on() {
        return;
    }
    PROF_STEP.with(|v| {
        if let Some(r) = v.borrow_mut().last_mut() {
            r[23] = before as u64;
            r[24] = after as u64;
        }
    });
}

fn prof_req_push(req: u32, model: u32, t_hdr: u64, t_read: u64, t_dec: u64, bytes_in: u64, t_steps_end: u64, rep: [u64; 4], fin: bool) {
    if !prof_on() {
        return;
    }
    let port: u64 = PROF_PORT.with(|p| p.borrow().parse().unwrap_or(0));
    let row = [req as u64, model as u64, port, PROF_T_CONN.with(|c| c.get()), t_hdr, t_read, t_dec, bytes_in, t_steps_end,
        rep[0], rep[1], rep[2], rep[3], fin as u64, prof_now()];
    PROF_REQ.with(|v| v.borrow_mut().push(row));
}

fn prof_write(path: &str, hdr: &str, rows: &[Vec<u64>]) {
    if rows.is_empty() {
        return;
    }
    let new = std::fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
    let mut out = String::with_capacity(rows.len() * 160 + hdr.len() + 1);
    if new {
        out.push_str(hdr);
        out.push('\n');
    }
    for r in rows {
        for (i, x) in r.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&x.to_string());
        }
        out.push('\n');
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = f.write_all(out.as_bytes());
    }
}

fn prof_flush() {
    let req: Vec<[u64; 15]> = PROF_REQ.with(|v| std::mem::take(&mut *v.borrow_mut()));
    let mut st: Vec<[u64; 25]> = PROF_STEP.with(|v| std::mem::take(&mut *v.borrow_mut()));
    // marcas da GPU -> duração na GPU de cada passo e intervalo desde o passo anterior (ns)
    let ts: Vec<u64> = PROF_TS_HOOK.with(|h| h.get()).map(|f| f()).unwrap_or_default();
    let mut prev_after: u64 = 0;
    for r in st.iter_mut() {
        let (b, a) = (r[23] as usize, r[24] as usize);
        r[23] = 0;
        r[24] = 0;
        if b > 0 && a > 0 && b <= ts.len() && a <= ts.len() {
            let (tb, ta) = (ts[b - 1], ts[a - 1]);
            r[23] = ta.saturating_sub(tb);
            if prev_after > 0 {
                r[24] = tb.saturating_sub(prev_after);
            }
            prev_after = ta;
        }
    }
    if req.is_empty() && st.is_empty() {
        return;
    }
    let port = PROF_PORT.with(|p| p.borrow().clone());
    prof_write(&format!("prof_req_{}.csv", port), PROF_REQ_HDR, &req.iter().map(|r| r.to_vec()).collect::<Vec<_>>());
    prof_write(&format!("prof_step_{}.csv", port), PROF_STEP_HDR, &st.iter().map(|r| r.to_vec()).collect::<Vec<_>>());
}


thread_local! {
    // Cache de pesos/bias já lidos do disco, chaveado pelo path do arquivo.
    // Conv e Gemm costumam ser chamados repetidas vezes com o mesmo
    // weight_path (mesma camada, requests diferentes) dentro do mesmo
    // processo — sem isso, cada chamada relia o .bin inteiro do zero.
    static WEIGHTS_CACHE: RefCell<HashMap<String, Arc<Vec<f32>>>> = RefCell::new(HashMap::new());
}

// 07/12: com o perfil ligado, soma o tempo e o tamanho dos pesos lidos no passo.
fn load_weights_file_cached(path: &str) -> Arc<Vec<f32>> {
    if !prof_on() {
        return load_weights_file_cached_inner(path);
    }
    let t = Instant::now();
    let v = load_weights_file_cached_inner(path);
    prof_w(t.elapsed().as_micros() as u64, v.len() as u64);
    v
}

fn load_weights_file_cached_inner(path: &str) -> Arc<Vec<f32>> {
    if path.is_empty() {
        return Arc::new(Vec::new());
    }
    WEIGHTS_CACHE.with(|cache| {
        if let Some(existing) = cache.borrow().get(path) {
            return existing.clone();
        }
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("Erro ao carregar pesos de {}: {:?}", path, e));
        let data = Arc::new(unsafe {
            std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4).to_vec()
        });
        cache.borrow_mut().insert(path.to_string(), data.clone());
        data
    })
}

mod bindings {
    use super::Component;
    wit_bindgen::generate!({
        generate_all,
    });
    export!(Component);
}

struct Component;

#[derive(Deserialize)]
struct RoutingTable {
    table: std::collections::HashMap<u8, String>,
    node_scores: std::collections::HashMap<u8, f32>,
    assignments: HashMap<u8, Vec<u8>>,
    // 09/11: corte por camada. Por modelo (chave = model_id em texto), faixas
    // de passos e o nó que as executa. Tem prioridade sobre `table` (rota por
    // tipo); passo fora de qualquer faixa, ou modelo sem entrada, continua
    // na rota por tipo, como antes.
    #[serde(default)]
    step_routes: HashMap<String, Vec<StepRange>>,
    // 12/11: histórico de cortes por versão (a requisição usa o da versão
    // carimbada no model_id; sem versão ou versão desconhecida = o atual).
    #[serde(default)]
    step_routes_hist: HashMap<String, HashMap<String, Vec<StepRange>>>,
}

#[derive(Deserialize, Debug, Clone)]
struct StepRange {
    de: u32,
    ate: u32,
    no: String,
}

// 09/11: endereço público deste grupo (o mesmo que o sys escreve na tabela:
// ip do nó + porta da caixa de entrada = porta interna − 10000). Usado para
// saber se uma faixa de step_routes é "minha" (executa aqui) ou de outro nó.
thread_local! {
    static SELF_ADDR: RefCell<String> = RefCell::new(String::new());
}

/// Destino REMOTO de um passo pela rota por camada: Some(endereço) só quando
/// o passo cai numa faixa de step_routes do modelo e essa faixa é de outro
/// grupo. None = sem faixa (vale a rota por tipo) ou a faixa é deste grupo.
fn step_route_dest(routing: &RoutingTable, model_id: u32, step: u32) -> Option<String> {
    // model_id = modelo (16 bits baixos) | versão do corte (16 bits altos).
    // 01/12: chave de rota = prioridade<<8 | modelo (16 bits baixos); versão nos 16 altos.
    let m = (model_id & 0xFFFF).to_string();
    let v = model_id >> 16;
    let hist = if v > 0 { routing.step_routes_hist.get(&m).and_then(|h| h.get(&v.to_string())) } else { None };
    if v > 0 && hist.is_none() {
        TRACE_MISS.with(|c| c.set(true));
    }
    let ranges = match hist { Some(r) => r, None => routing.step_routes.get(&m)? };
    let r = ranges.iter().find(|r| r.de <= step && step <= r.ate)?;
    let is_self = SELF_ADDR.with(|a| *a.borrow() == r.no);
    if is_self { None } else { Some(r.no.clone()) }
}

/// Para onde um passo iria por rede (rota por camada ou, sem ela, por tipo
/// quando o kernel não está neste binário). None = executa aqui.
fn remote_dest_for(routing: &RoutingTable, graph: &ModelGraph, model_id: u32, step: u32) -> Option<String> {
    if let Some(d) = step_route_dest(routing, model_id, step) {
        return Some(d);
    }
    let kt = graph.steps.iter().find(|s| s.step == step)?.kernel_type;
    if LOCAL_KERNELS.contains(&kt) { None } else { routing.table.get(&kt).cloned() }
}

// Passos extras de um envio agrupado: u32 LE em sequência no campo `kernels`
// (que não era usado). Um tensor que vai para 2+ passos no mesmo nó (ramo
// residual) atravessa a rede uma vez só.
// 09/11 (item 3): CAIXA DE SAÍDA. Conexões de saída persistentes, uma por
// destino, reaproveitadas entre saltos e entre requisições. Antes: conexão
// TCP nova a cada salto (handshake + slow start + espera do fechamento =
// ~6,9 RTTs por salto). Agora: escreve o quadro numa conexão já aberta e
// espera 1 byte de ack da caixa de entrada (~1 RTT + bytes/banda).
// Protocolo compatível: a caixa de entrada nova responde 1 byte e continua
// lendo; um destino antigo (ou um grupo sem caixa de entrada) fecha a
// conexão — aí a leitura do ack devolve 0 e a conexão sai do cache (o envio
// valeu, só não é reaproveitada).
// Desligar (para medir antes × depois, ao vivo, sem recompilar): criar o
// arquivo `outbox_off` no diretório do sys (sys_test/). O runtime não repassa
// variáveis de ambiente ao componente, por isso é arquivo e não variável.
thread_local! {
    static OUTBOX: RefCell<HashMap<String, TcpStream>> = RefCell::new(HashMap::new());
}

fn outbox_enabled() -> bool {
    !std::path::Path::new("outbox_off").exists()
}

struct SendStats {
    connect_us: u64,
    write_us: u64,
    ack_us: u64,
    reused: bool,
    retried: bool,
}

/// Escreve o quadro inteiro numa chamada só (tamanho + conteúdo) e espera o ack.
fn write_and_ack(stream: &mut TcpStream, frame: &[u8]) -> std::io::Result<(u64, u64, usize)> {
    let t_w = Instant::now();
    stream.write_all(frame)?;
    stream.flush()?;
    let write_us = t_w.elapsed().as_micros() as u64;
    let t_a = Instant::now();
    let mut ack = [0u8; 1];
    let n = loop {
        match stream.read(&mut ack) {
            Ok(n) => break n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    };
    Ok((write_us, t_a.elapsed().as_micros() as u64, n))
}

/// Envia `frame` (já com o u32 BE do tamanho na frente) para `addr`.
fn send_frame(addr: &str, frame: &[u8]) -> std::io::Result<SendStats> {
    let use_cache = outbox_enabled();
    // 1ª tentativa: conexão do cache, se houver.
    if use_cache {
        let cached = OUTBOX.with(|o| o.borrow_mut().remove(addr));
        if let Some(mut s) = cached {
            match write_and_ack(&mut s, frame) {
                Ok((write_us, ack_us, 1)) => {
                    OUTBOX.with(|o| o.borrow_mut().insert(addr.to_string(), s));
                    return Ok(SendStats { connect_us: 0, write_us, ack_us, reused: true, retried: false });
                }
                // 0 bytes ou erro numa conexão reaproveitada: o outro lado
                // fechou (reinício da caixa de entrada). Reenvia numa nova.
                _ => {}
            }
            return send_new(addr, frame, use_cache, true);
        }
    }
    send_new(addr, frame, use_cache, false)
}

fn send_new(addr: &str, frame: &[u8], use_cache: bool, retried: bool) -> std::io::Result<SendStats> {
    let t_c = Instant::now();
    let mut s = TcpStream::connect(addr)?;
    let _ = s.set_nodelay(true); // pode não existir no WASI; o quadro vai numa escrita só
    let connect_us = t_c.elapsed().as_micros() as u64;
    let (write_us, ack_us, n) = write_and_ack(&mut s, frame)?;
    if use_cache && n == 1 {
        OUTBOX.with(|o| o.borrow_mut().insert(addr.to_string(), s));
    }
    Ok(SendStats { connect_us, write_us, ack_us, reused: false, retried })
}

fn encode_extra_steps(steps: &[u32]) -> Vec<u8> {
    let mut v = Vec::with_capacity(steps.len() * 4);
    for s in steps { v.extend_from_slice(&s.to_le_bytes()); }
    v
}

fn decode_extra_steps(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[derive(Deserialize, Debug, Clone, Default)]
struct OutputRoute {
    to_step: u32,
    output_index: u32,
}

// Espelha o formato emitido pelo onnx_to_dfg.py pros params de Concat
// (kernel_type 14): {"const": bool, "step": Option<u32>, "shape": [i64, ...]}.
#[derive(Deserialize, Debug, Clone, Default)]
struct InputOrderEntry {
    #[serde(default, rename = "const")]
    is_const: bool,
    #[serde(default)]
    step: Option<u32>,
    #[serde(default)]
    shape: Vec<i64>,
}

#[derive(Deserialize, Debug, Clone, Default)]
struct LayerParams {
    #[serde(default)]
    weight_path: String,
    #[serde(default)]
    bias_path: String,
    #[serde(default)]
    groups: u32,
    #[serde(default)]
    scale_path: String,
    #[serde(default)]
    beta_path: String,
    #[serde(default)]
    mean_path: String,
    #[serde(default)]
    var_path: String,
    #[serde(default)]
    epsilon: f32,
    #[serde(default)]
    channels: u32,
    #[serde(default)]
    cin: u32,
    #[serde(default)]
    cout: u32,
    #[serde(default)]
    h_in: u32,
    #[serde(default)]
    w_in: u32,
    #[serde(default)]
    kh: u32,
    #[serde(default)]
    kw: u32,
    #[serde(default)]
    stride: u32,
    #[serde(default)]
    padding: u32,
    #[serde(default)]
    in_features: u32,
    #[serde(default)]
    out_features: u32,
    #[serde(default)]
    const_path: String,
    #[serde(default)]
    const_shape: Vec<u32>,
    // --- Split (13) ---
    #[serde(default)]
    axis: u32,
    #[serde(default)]
    input_shape: Vec<i64>,
    // None = split igual (opset 18 "num_outputs", sem tamanhos explícitos).
    #[serde(default)]
    split: Option<Vec<u32>>,
    #[serde(default)]
    num_outputs: u32,
    // --- Concat (14) ---
    #[serde(default)]
    input_order: Vec<InputOrderEntry>,
    // --- Resize (18) --- channels/h_in/w_in já existem acima, reusados.
    #[serde(default)]
    scale_h: f32,
    #[serde(default)]
    scale_w: f32,
    #[serde(default)]
    mode: String,
    // --- Transpose (16) --- input_shape já existe acima, reusado (Split).
    #[serde(default)]
    perm: Vec<u32>,
    // --- MatMul (17) --- -1 = dimensão desconhecida (mesmo fallback do
    // Split/Transpose, convertido pra 1 na chamada). lhs_step/rhs_step =
    // step que produziu node.input[0]/node.input[1] (None quando aquele
    // lado é constante — ver lhs_const_path/rhs_const_path).
    #[serde(default)]
    lhs_shape: Vec<i64>,
    #[serde(default)]
    rhs_shape: Vec<i64>,
    #[serde(default)]
    lhs_step: Option<u32>,
    #[serde(default)]
    rhs_step: Option<u32>,
    #[serde(default)]
    lhs_const_path: String,
    #[serde(default)]
    rhs_const_path: String,
    // --- Slice (19) --- input_shape já existe acima, reusado (Split/
    // Transpose/MatMul). starts/ends/steps em i64 (podem ter sentinelas
    // enormes do ONNX, ex: INT64_MAX pra "até o fim"), clampados pra i32 na
    // hora de chamar o kernel (ver rust_match do 19). axes é Vec<u32>
    // (plural, distinto do `axis` singular do Split/Softmax) — já vem
    // normalizado (não-negativo) pelo onnx_to_dfg.py.
    #[serde(default)]
    starts: Vec<i64>,
    #[serde(default)]
    ends: Vec<i64>,
    #[serde(default)]
    axes: Vec<u32>,
    #[serde(default)]
    steps: Vec<i64>,
    // --- Sub/Div (20/21) --- const_path/const_shape já existem acima
    // (reusados do Mul). const_is_first = true quando node.input[0] é a
    // constante (ex: anchor_points - pred, não pred - anchor_points) —
    // Sub/Div não são comutativos como Mul, então a ordem importa.
    #[serde(default)]
    const_is_first: bool,
}

#[derive(Deserialize, Debug, Clone)]
struct StepNode {
    step: u32,
    #[serde(default)]
    name: String,
    kernel_type: u8,
    #[serde(default)]
    params: LayerParams,
    #[serde(default)]
    next_steps: Vec<u32>,
    // Preenchido pelo onnx_to_dfg.py só pra steps com >1 saída roteada
    // individualmente (Split é sempre um deles). Usado em vez de next_steps
    // genérico quando presente.
    #[serde(default)]
    output_routes: Vec<OutputRoute>,
}

#[derive(Deserialize, Debug)]
struct ModelGraph {
    model: String,
    steps: Vec<StepNode>,
}

/// Entrada do registro central de modelos (resnet/models.json, gerado e
/// mantido pelo onnx_to_dfg.py — ver claude/project-state.md). Mesmo schema
/// usado pelo handler/orquestrador.
#[derive(Deserialize, Debug, Clone)]
struct ModelEntry {
    name: String,
    dfg_path: String,
    #[allow(dead_code)]
    kernels: Vec<u8>,
}

type ModelsRegistry = HashMap<String, ModelEntry>;

/// Caminho do registro central, FLAT dentro do cwd deste processo composto
/// (herda o cwd de quem o spawna — o sys, em sys_test/). NÃO usar "../" aqui:
/// o wasi-gfx-runtime roda o componente sob um sandbox WASI que proíbe
/// escapar do diretório pré-aberto via ".." mesmo quando o arquivo real
/// existe (erro observado: PermissionDenied / "Operation not permitted" ao
/// tentar abrir "../models.json" — ver claude/project-state.md, 28/10). O
/// sys agora copia resnet/models.json pra dentro de sys_test/models.json
/// antes de cada spawn (ver build_and_launch em sys_test/src/main.rs).
const MODELS_JSON_PATH: &str = "models.json";

/// Carrega TODOS os modelos cadastrados em models.json de uma vez, no boot
/// do processo — substitui o antigo "resnet18DFG.json" fixo, que era
/// compartilhado por qualquer request/modelo (ver claude/project-state.md).
/// Cada request escolhe o grafo certo via input_img.model_id em
/// handle_client, sem reabrir arquivo por request.
fn load_all_model_graphs() -> HashMap<u32, ModelGraph> {
    let registry: ModelsRegistry = read_json_file(MODELS_JSON_PATH).unwrap_or_else(|e| {
        panic!("Erro ao ler/parsear {} (registro central de modelos): {}", MODELS_JSON_PATH, e)
    });

    let mut graphs: HashMap<u32, ModelGraph> = HashMap::new();
    for (id_str, entry) in registry.iter() {
        let id: u32 = match id_str.parse() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("[AVISO] model_id '{}' em {} não é um u32 válido, ignorando.", id_str, MODELS_JSON_PATH);
                continue;
            }
        };
        // dfg_path no models.json é tipo "sys_test/resnet50.json" (relativo
        // a resnet/), mas o DFG real já está FLAT no cwd deste processo
        // (sys_test/ é o próprio cwd) — então usamos só o nome do arquivo,
        // sem nenhum componente de diretório, pelo mesmo motivo do
        // MODELS_JSON_PATH acima (sandbox WASI não deixa escapar via "..",
        // e aqui nem precisaria: o arquivo já está no mesmo diretório).
        let graph_filename = std::path::Path::new(&entry.dfg_path)
            .file_name()
            .unwrap_or_else(|| panic!("dfg_path '{}' do modelo '{}' (id {}) sem nome de arquivo válido", entry.dfg_path, entry.name, id));
        let graph_path = std::path::Path::new(graph_filename);
        let graph: ModelGraph = read_json_file(&graph_path.to_string_lossy()).unwrap_or_else(|e| {
            panic!("Erro ao ler/parsear o grafo '{}' do modelo '{}' (id {}): {}", graph_path.display(), entry.name, id, e)
        });
        graphs.insert(id, graph);
    }
    graphs
}

// 31/10: estado de junção (join) por request, PERSISTENTE entre conexões.
// Antes os buffers eram locais a cada handle_client (uma conexão TCP): com os
// kernels em grupos diferentes, os dois ramos de um Add/Concat/MatMul/Sub/Div
// chegam por conexões separadas e nunca se encontravam. Agora, no início de
// cada conexão, o estado da request é retirado deste mapa (ou criado vazio) e,
// no fim, devolvido se ainda houver ramo esperando. Os rust_match não mudam.
#[derive(Default)]
struct JoinState {
    add_branches: HashMap<u32, Vec<f32>>,
    mul_branches: HashMap<u32, Vec<f32>>,
    concat_branches: HashMap<u32, HashMap<u32, VecDeque<Vec<f32>>>>,
    matmul_branches: HashMap<u32, HashMap<u32, Vec<f32>>>,
    sub_branches: HashMap<u32, Vec<f32>>,
    div_branches: HashMap<u32, Vec<f32>>,
    sub_slots: HashMap<u32, HashMap<u32, Vec<f32>>>,
    div_slots: HashMap<u32, HashMap<u32, Vec<f32>>>,
}

impl JoinState {
    fn is_empty(&self) -> bool {
        self.add_branches.is_empty() && self.mul_branches.is_empty()
            && self.concat_branches.is_empty() && self.matmul_branches.is_empty()
            && self.sub_branches.is_empty() && self.div_branches.is_empty()
            && self.sub_slots.is_empty() && self.div_slots.is_empty()
    }
}

// 31/10: relê a routing_table.json a cada conexão. Antes ela era lida uma vez
// no boot do grupo, e um grupo que subiu antes de outro nunca sabia que o
// outro existia ("Kernel tipo X não está neste nó nem na routing_table").
// Falha de leitura/parse (ex.: o sys reescrevendo o arquivo) -> usa a do boot.
// 04/11 (otimização A1): só relê quando a data de modificação (ou o tamanho)
// do arquivo muda; e lê inteiro de uma vez (antes: from_reader sem buffer,
// uma chamada WASI por byte, a cada conexão — ~5 ms por salto no E4).
// Editar a tabela continua tendo efeito na conexão seguinte.
thread_local! {
    static ROUTING_CACHE: RefCell<Option<(std::time::SystemTime, u64, Rc<RoutingTable>)>> = RefCell::new(None);
}

fn reload_routing() -> Option<Rc<RoutingTable>> {
    let meta = std::fs::metadata("routing_table.json").ok();
    let key = meta.as_ref().and_then(|m| m.modified().ok().map(|t| (t, m.len())));
    if let Some((mtime, len)) = key {
        let hit = ROUTING_CACHE.with(|c| {
            c.borrow().as_ref().and_then(|(t, l, r)| if *t == mtime && *l == len { Some(Rc::clone(r)) } else { None })
        });
        if hit.is_some() {
            return hit;
        }
    }
    let fresh: RoutingTable = read_json_file("routing_table.json").ok()?;
    let fresh = Rc::new(fresh);
    if let Some((mtime, len)) = key {
        ROUTING_CACHE.with(|c| *c.borrow_mut() = Some((mtime, len, Rc::clone(&fresh))));
    }
    Some(fresh)
}

// Kernels não presentes neste binário caem no braço `_` do match abaixo e
// são despachados via TCP para o endereço indicado na routing_table para
// aquele kernel_type. Kernels presentes rodam direto, sem rede.
fn handle_client(
    mut stream: TcpStream,
    initialized: &mut i32,
    graphs: &HashMap<u32, ModelGraph>,
    routing: &RoutingTable,
    pending_joins: &mut HashMap<u32, JoinState>,
) -> std::io::Result<()> {
    let _log_guard = LogFlushGuard;
    prof_conn_begin(); // 07/12
    let fresh_routing = reload_routing();
    let routing: &RoutingTable = fresh_routing.as_deref().unwrap_or(routing);
    let mut len_buf = [0u8; 4];

    loop {
        let start_receive = Instant::now();
        if let Err(e) = stream.read_exact(&mut len_buf) {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                break;
            }
            return Err(e);
        }

        let prof_t_hdr = prof_now(); // 07/12
        let len = u32::from_be_bytes(len_buf) as usize;
        vprintln!("Recebendo payload de {} bytes...", len);

        let mut buffer = vec![0u8; len];
        stream.read_exact(&mut buffer)?;
        let _ = stream.shutdown(Shutdown::Both);
        let net_in_us = start_receive.elapsed().as_micros() as u64; // [T]
        let prof_t_read = prof_now(); // 07/12
        let prof_bytes_in = (len + 4) as u64;

        let t_de = Instant::now(); // [T]
        let mut input_img: WitData = decode_frame(&buffer);
        TRACE_MID.with(|c| c.set(input_img.model_id)); // 01/12
        TRACE_MISS.with(|c| c.set(false));
        let deserialize_us = t_de.elapsed().as_micros() as u64; // [T]
        let prof_t_dec = prof_now(); // 07/12

        // Seleciona o grafo do modelo pedido por esta request (antes: um
        // único grafo fixo pra qualquer model_id — ver claude/project-state.md).
        let graph = graphs.get(&(input_img.model_id & 0xFF)).unwrap_or_else(|| {
            panic!("model_id {} não encontrado no registro de grafos (models.json)", input_img.model_id & 0xFF)
        });

        *initialized += 1; // [T] contador de requisições atendidas por este processo
        let call_idx = *initialized; // [T]
        let ts_unix_ms = std::time::SystemTime::now() // [T]
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        // Terceiro elemento da tupla = step de origem (from_step), propagado
        // igual ao `next_status.from_step = current_step` dos receivers isolados.
        let mut queue: VecDeque<(u32, Vec<f32>, u32)> = VecDeque::new();
        // Buffers de junção desta request: retomados de conexões anteriores
        // (ramos que chegaram antes por outra conexão) — ver JoinState.
        let JoinState {
            mut add_branches,
            mut mul_branches,
            mut concat_branches,
            mut matmul_branches,
            mut sub_branches,
            mut div_branches,
            mut sub_slots,
            mut div_slots,
        } = pending_joins.remove(&input_img.request).unwrap_or_default();

        // 09/11: envio agrupado — o mesmo tensor também alimenta os passos
        // extras listados em `kernels` (mesma origem).
        for extra in decode_extra_steps(&input_img.kernels) {
            queue.push_back((extra, input_img.input.clone(), input_img.from_step));
        }
        // A4: move o tensor recebido em vez de copiar.
        queue.push_back((input_img.current_kernel, std::mem::take(&mut input_img.input), input_img.from_step));
        // 12/11: passos recebidos pela rede rodam aqui (quem enviou já decidiu
        // a rota); a tabela local só vale para os passos seguintes.
        let pinned: Vec<u32> = queue.iter().map(|q| q.0).collect();

        let mut final_output: Vec<f32> = Vec::new();
        let mut final_from_step: u32 = 0;
        let mut reached_final = false;
        let reply_to = input_img.reply_to.clone();
        let request_id = input_img.request;

        while let Some((current_step, mut current_input, origin_step)) = queue.pop_front() {
            let current_node = graph.steps.iter().find(|s| s.step == current_step)
                .unwrap_or_else(|| panic!("Step {} não encontrado no grafo", current_step));

            vprintln!("==> Executando Step {} | Camada: '{}' | Tipo: {}", current_step, current_node.name, current_node.kernel_type);

            let p = &current_node.params;
            let computed_output: Vec<f32>;
            let input_len = current_input.len(); // [T]

            // [T] Timing no nível de STEP INTEIRO (inclui carregar pesos +
            // executar o kernel), não decomposto como nos receivers isolados
            // (que separam weights_load de kernel_call). Decompor exigiria
            // reescrever os 9 rust_match do catálogo KERNELS individualmente.
            let t_step = Instant::now(); // [T]
            let prof_t_start = prof_now(); // 07/12
            prof_step_begin();

            // 09/11: rota por camada primeiro. Se o passo é de outro nó, vai
            // pro braço de rede mesmo que o kernel exista aqui (tipo 0 não
            // existe no catálogo, então cai no `_`).
            let step_dest = if pinned.contains(&current_step) && LOCAL_KERNELS.contains(&current_node.kernel_type) {
                None
            } else {
                step_route_dest(routing, input_img.model_id, current_step)
            };
            let dispatch_kt: u8 = if step_dest.is_some() { 0 } else { current_node.kernel_type };

            // ===== 10/11 (4c): via residente na GPU =====
            let gpu_in = gpu_reg_take(request_id, origin_step, current_step);
            if step_dest.is_none() && (lane_eligible(graph, routing, input_img.model_id, current_step) || (pinned.contains(&current_step) && lane_kind_ok(graph, current_step))) {
                let dev = group_device();
                let inp: GpuT = match gpu_in {
                    Some(t) => t,
                    None => {
                        let prof_tu = Instant::now();
                        let t = gpu_upload(&dev, &current_input);
                        prof_add_up(prof_tu.elapsed().as_micros() as u64);
                        t
                    }
                };
                let in_len = inp.len; // [T]
                let prof_ts_b = gpu_ts_mark(&dev); // 07/12
                let out: Option<GpuT> = match current_node.kernel_type {
                1 => {
                    let wkey = p.weight_path.clone();
                    let wtag = format!("1:{}", wkey);
                    if !GPU_W_LOADED.with(|l| l.borrow().contains(&wtag)) {
                        let weights = load_weights_file_cached(&p.weight_path);
                        let bias = load_weights_file_cached(&p.bias_path);
                        bindings::planner::convworld::plan::conv_load_weights(&dev, &wkey, weights.as_slice(), bias.as_slice());
                        GPU_W_LOADED.with(|l| l.borrow_mut().insert(wtag));
                    }
                    let g = if p.groups == 0 { 1 } else { p.groups };
                    let oh = ((p.h_in + 2 * p.padding - p.kh) / p.stride) + 1;
                    let ow = ((p.w_in + 2 * p.padding - p.kw) / p.stride) + 1;
                    let b = bindings::planner::convworld::plan::conv_r(&dev, &wkey, p.cout, p.cin, p.h_in, p.w_in, p.kh, p.kw, p.stride, p.padding, g, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: (p.cout * oh * ow) as usize })
                }
                2 => {
                    let wkey = p.scale_path.clone();
                    let wtag = format!("2:{}", wkey);
                    if !GPU_W_LOADED.with(|l| l.borrow().contains(&wtag)) {
                        let sc = load_weights_file_cached(&p.scale_path);
                        let be = load_weights_file_cached(&p.beta_path);
                        let me = load_weights_file_cached(&p.mean_path);
                        let va = load_weights_file_cached(&p.var_path);
                        bindings::planner::bnworld::plan::bn_load_weights(&dev, &wkey, sc.as_slice(), be.as_slice(), me.as_slice(), va.as_slice());
                        GPU_W_LOADED.with(|l| l.borrow_mut().insert(wtag));
                    }
                    let b = bindings::planner::bnworld::plan::bn_r(&dev, &wkey, p.channels, p.h_in, p.w_in, p.epsilon, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: inp.len })
                }
                3 => {
                    let b = opsgpu::unary_r(&dev, 2, inp.len as u32, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: inp.len })
                }
                4 => {
                    let oh = ((p.h_in + 2 * p.padding - p.kh) / p.stride) + 1;
                    let ow = ((p.w_in + 2 * p.padding - p.kw) / p.stride) + 1;
                    let b = bindings::planner::maxpoolworld::plan::maxpool_r(&dev, p.channels, p.h_in, p.w_in, p.kh, p.kw, p.stride, p.padding, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: (p.channels * oh * ow) as usize })
                }
                5 => {
                    if !p.const_path.is_empty() {
                        // Add com constante (decode do YOLO): agora também na GPU
                        let c = gpu_const(&dev, &p.const_path);
                        Some(gpu_binop(&dev, 0, &inp, &c))
                    } else {
                    // Junção do resíduo na GPU. O 1º ramo espera em GPU_ADD_JOIN
                    // (ou já está no join de CPU, se chegou antes pela rede).
                    let key = (request_id, current_step);
                    let other = GPU_ADD_JOIN.with(|j| j.borrow_mut().remove(&key))
                        .or_else(|| add_branches.remove(&current_step).map(|h| gpu_upload(&dev, &h)));
                    match other {
                        Some(o) => Some(gpu_binop(&dev, 0, &o, &inp)),
                        None => {
                            GPU_ADD_JOIN.with(|j| j.borrow_mut().insert(key, inp.clone()));
                            None
                        }
                    }
                    }
                }
                6 => {
                    let ch = p.channels.max(1);
                    let b = bindings::planner::gapworld::plan::gap_r(&dev, ch, (inp.len as u32) / ch, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: ch as usize })
                }
                7 => Some(inp.clone()),
                8 => {
                    let wkey = p.weight_path.clone();
                    let wtag = format!("8:{}", wkey);
                    if !GPU_W_LOADED.with(|l| l.borrow().contains(&wtag)) {
                        let weights = load_weights_file_cached(&p.weight_path);
                        let bias = load_weights_file_cached(&p.bias_path);
                        bindings::planner::gemmworld::plan::gemm_load_weights(&dev, &wkey, weights.as_slice(), bias.as_slice());
                        GPU_W_LOADED.with(|l| l.borrow_mut().insert(wtag));
                    }
                    let b = bindings::planner::gemmworld::plan::gemm_r(&dev, &wkey, p.in_features, p.out_features, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: p.out_features as usize })
                }
                9 => Some(inp.clone()),
                10 => {
                    let b = opsgpu::unary_r(&dev, 0, inp.len as u32, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: inp.len })
                }
                11 => {
                    if !p.const_path.is_empty() {
                        let c = gpu_const(&dev, &p.const_path);
                        Some(gpu_binop(&dev, 2, &inp, &c))
                    } else {
                        match gpu_join_take_any(request_id, current_step) {
                            Some(first) => Some(gpu_binop(&dev, 2, &first, &inp)),
                            None => {
                                gpu_join_put(request_id, current_step, origin_step, inp.clone());
                                None
                            }
                        }
                    }
                }
                12 => {
                    let b = opsgpu::unary_r(&dev, 1, inp.len as u32, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: inp.len })
                }
                13 => {
                    if current_node.output_routes.is_empty() {
                        panic!("Step {} (Split) sem output_routes — grafo desatualizado?", current_step);
                    }
                    let shape = shape_u32(&p.input_shape);
                    let sizes: Vec<u32> = match &p.split {
                        Some(s) => s.clone(),
                        None => {
                            let n = p.num_outputs.max(1);
                            let total = *shape.get(p.axis as usize).unwrap_or(&0);
                            assert_eq!(total % n, 0, "Split step {}: shape[axis]={} não divide igualmente em num_outputs={}", current_step, total, n);
                            vec![total / n; n as usize]
                        }
                    };
                    let ax = p.axis as usize;
                    let outer: u32 = shape[..ax].iter().product();
                    let inner: u32 = shape[ax + 1..].iter().product();
                    let total_axis: u32 = sizes.iter().sum();
                    let mut outs: Vec<GpuT> = Vec::new();
                    let mut off = 0u32;
                    for &sz in sizes.iter() {
                        let chunk = sz * inner;
                        let o = gpu_alloc(&dev, (outer * chunk) as usize);
                        opsgpu::copy_strided(&dev, outer, chunk, total_axis * inner, off * inner, chunk, 0, &inp.buf, &o.buf);
                        outs.push(o);
                        off += sz;
                    }
                    let prof_ts_a = gpu_ts_mark(&dev);
                    prof_step_push(request_id, current_step, 13, 4, prof_t_start, t_step.elapsed().as_micros() as u64, inp.len, outs.iter().map(|o| o.len).sum::<usize>(), [0u64; 6]);
                    prof_ts_attach(prof_ts_b, prof_ts_a);
                    {
                        let log_linha = serde_json::json!({
                            "request": request_id,
                            "kernel_id": 13u8,
                            "step": current_step,
                            "layer_name": current_node.name,
                            "dispatch": "gpu-resident-split",
                            "output_routes": current_node.output_routes.iter().map(|r| (r.to_step, r.output_index)).collect::<Vec<_>>(),
                            "input_len": inp.len,
                            "timing_us": { "net_in": net_in_us, "deserialize": deserialize_us, "kernel_call": t_step.elapsed().as_micros() as u64 }
                        });
                        log_push(log_linha.to_string());
                    }
                    let resident = !gpu_resident_off();
                    for route in current_node.output_routes.iter() {
                        let t = outs.get(route.output_index as usize).unwrap_or_else(|| {
                            panic!("Split step {}: output_routes aponta output_index {} mas há {} fatias", current_step, route.output_index, outs.len())
                        }).clone();
                        if resident && lane_eligible(graph, routing, input_img.model_id, route.to_step) {
                            gpu_reg_put(request_id, current_step, route.to_step, t);
                            queue.push_back((route.to_step, Vec::new(), current_step));
                        } else {
                            queue.push_back((route.to_step, gpu_download(&dev, &t), current_step));
                        }
                    }
                    continue;
                }
                14 => {
                    if p.input_order.is_empty() {
                        panic!("Step {} (Concat) sem input_order nos params — grafo desatualizado?", current_step);
                    }
                    if p.input_order.iter().any(|e| e.is_const) {
                        panic!("Concat step {}: entrada constante no input_order ainda não é suportada", current_step);
                    }
                    gpu_join_put(request_id, current_step, origin_step, inp.clone());
                    if gpu_join_count(request_id, current_step) < p.input_order.len() {
                        None
                    } else {
                        let shapes: Vec<Vec<u32>> = p.input_order.iter().map(|e| shape_u32(&e.shape)).collect();
                        let ax = p.axis as usize;
                        let outer: u32 = shapes[0][..ax].iter().product();
                        let inner: u32 = shapes[0][ax + 1..].iter().product();
                        let total_axis: u32 = shapes.iter().map(|s| s[ax]).sum();
                        // 09/12: até 4 entradas, o Concat inteiro numa chamada do opsgpu (um envio só).
                        let srcs: Vec<GpuT> = p.input_order.iter().map(|e| {
                            let src_step = e.step.unwrap_or_else(|| panic!("Concat step {}: entrada sem step de origem", current_step));
                            gpu_join_take(request_id, current_step, src_step)
                                .unwrap_or_else(|| panic!("Concat step {}: faltou o ramo do step {}", current_step, src_step))
                        }).collect();
                        let total_len = (outer * total_axis * inner) as usize;
                        let out = if srcs.len() <= 4 {
                            let lens: Vec<u32> = shapes.iter().map(|s| s[ax]).collect();
                            let r: Vec<&webgpu::GpuBuffer> = (0..4).map(|i| &*srcs[if i < srcs.len() { i } else { 0 }].buf).collect();
                            let b = opsgpu::concat_r(&dev, outer, inner, &lens, r[0], r[1], r[2], r[3]);
                            GpuT { buf: Rc::new(b), len: total_len }
                        } else {
                            let out = gpu_alloc(&dev, total_len);
                            let mut run = 0u32;
                            for (src, sh) in srcs.iter().zip(shapes.iter()) {
                                let chunk = sh[ax] * inner;
                                opsgpu::copy_strided(&dev, outer, chunk, chunk, 0, total_axis * inner, run * inner, &src.buf, &out.buf);
                                run += sh[ax];
                            }
                            out
                        };
                        gpu_join_clear(request_id, current_step);
                        Some(out)
                    }
                }
                15 => Some(inp.clone()),
                16 => {
                    let shape = shape_u32(&p.input_shape);
                    let b = opsgpu::transpose_r(&dev, &shape, &p.perm, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: inp.len })
                }
                17 => {
                    let pair: Option<(GpuT, GpuT)> = if !p.lhs_const_path.is_empty() {
                        Some((gpu_const(&dev, &p.lhs_const_path), inp.clone()))
                    } else if !p.rhs_const_path.is_empty() {
                        Some((inp.clone(), gpu_const(&dev, &p.rhs_const_path)))
                    } else {
                        let l = p.lhs_step.unwrap_or_else(|| panic!("Step {}: MatMul sem params.lhs_step — grafo desatualizado?", current_step));
                        let r = p.rhs_step.unwrap_or_else(|| panic!("Step {}: MatMul sem params.rhs_step — grafo desatualizado?", current_step));
                        if l == r {
                            panic!("Step {}: MatMul com lhs_step == rhs_step ({}) não é suportado", current_step, l);
                        }
                        gpu_join_pair(request_id, current_step, origin_step, &inp, l, r)
                    };
                    match pair {
                        Some((a, b)) => {
                            let (buf, n) = opsgpu::matmul_r(&dev, &shape_u32(&p.lhs_shape), &shape_u32(&p.rhs_shape), &a.buf, &b.buf);
                            Some(GpuT { buf: Rc::new(buf), len: n as usize })
                        }
                        None => None,
                    }
                }
                18 => {
                    let (b, n) = opsgpu::resize_r(&dev, p.channels, p.h_in, p.w_in, p.scale_h, p.scale_w, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: n as usize })
                }
                19 => {
                    let shape = shape_u32(&p.input_shape);
                    let starts: Vec<i32> = p.starts.iter().map(|&v| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32).collect();
                    let ends: Vec<i32> = p.ends.iter().map(|&v| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32).collect();
                    let steps: Vec<i32> = p.steps.iter().map(|&v| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32).collect();
                    let (b, n) = opsgpu::slice_r(&dev, &shape, &starts, &ends, &p.axes, &steps, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: n as usize })
                }
                20 => {
                    if !p.const_path.is_empty() {
                        let c = gpu_const(&dev, &p.const_path);
                        Some(if p.const_is_first { gpu_binop(&dev, 1, &c, &inp) } else { gpu_binop(&dev, 1, &inp, &c) })
                    } else {
                        match (p.lhs_step, p.rhs_step) {
                            (Some(l), Some(r)) if l == r => Some(gpu_binop(&dev, 1, &inp, &inp)),
                            (Some(l), Some(r)) => gpu_join_pair(request_id, current_step, origin_step, &inp, l, r)
                                .map(|(a, b)| gpu_binop(&dev, 1, &a, &b)),
                            _ => match gpu_join_take_any(request_id, current_step) {
                                Some(first) => Some(gpu_binop(&dev, 1, &first, &inp)),
                                None => {
                                    gpu_join_put(request_id, current_step, origin_step, inp.clone());
                                    None
                                }
                            },
                        }
                    }
                }
                21 => {
                    if !p.const_path.is_empty() {
                        let c = gpu_const(&dev, &p.const_path);
                        Some(if p.const_is_first { gpu_binop(&dev, 3, &c, &inp) } else { gpu_binop(&dev, 3, &inp, &c) })
                    } else {
                        match (p.lhs_step, p.rhs_step) {
                            (Some(l), Some(r)) if l == r => Some(gpu_binop(&dev, 3, &inp, &inp)),
                            (Some(l), Some(r)) => gpu_join_pair(request_id, current_step, origin_step, &inp, l, r)
                                .map(|(a, b)| gpu_binop(&dev, 3, &a, &b)),
                            _ => match gpu_join_take_any(request_id, current_step) {
                                Some(first) => Some(gpu_binop(&dev, 3, &first, &inp)),
                                None => {
                                    gpu_join_put(request_id, current_step, origin_step, inp.clone());
                                    None
                                }
                            },
                        }
                    }
                }
                22 => {
                    let shape = shape_u32(&p.input_shape);
                    let b = opsgpu::softmax_r(&dev, &shape, p.axis, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: inp.len })
                }
                23 => {
                    let wkey = p.weight_path.clone();
                    let wtag = format!("23:{}", wkey);
                    if !GPU_W_LOADED.with(|l| l.borrow().contains(&wtag)) {
                        let weights = load_weights_file_cached(&p.weight_path);
                        let bias = load_weights_file_cached(&p.bias_path);
                        let sc = load_weights_file_cached(&p.scale_path);
                        let be = load_weights_file_cached(&p.beta_path);
                        let me = load_weights_file_cached(&p.mean_path);
                        let va = load_weights_file_cached(&p.var_path);
                        bindings::planner::convbnworld::plan::convbn_load_weights(&dev, &wkey, p.epsilon, weights.as_slice(), bias.as_slice(), sc.as_slice(), be.as_slice(), me.as_slice(), va.as_slice());
                        GPU_W_LOADED.with(|l| l.borrow_mut().insert(wtag));
                    }
                    let g = if p.groups == 0 { 1 } else { p.groups };
                    let oh = ((p.h_in + 2 * p.padding - p.kh) / p.stride) + 1;
                    let ow = ((p.w_in + 2 * p.padding - p.kw) / p.stride) + 1;
                    let b = bindings::planner::convbnworld::plan::convbn_r(&dev, &wkey, p.cout, p.cin, p.h_in, p.w_in, p.kh, p.kw, p.stride, p.padding, g, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: (p.cout * oh * ow) as usize })
                }
                24 => {
                    let wkey = p.weight_path.clone();
                    let wtag = format!("24:{}", wkey);
                    if !GPU_W_LOADED.with(|l| l.borrow().contains(&wtag)) {
                        let weights = load_weights_file_cached(&p.weight_path);
                        let bias = load_weights_file_cached(&p.bias_path);
                        let sc = load_weights_file_cached(&p.scale_path);
                        let be = load_weights_file_cached(&p.beta_path);
                        let me = load_weights_file_cached(&p.mean_path);
                        let va = load_weights_file_cached(&p.var_path);
                        bindings::planner::convbnreluworld::plan::convbnrelu_load_weights(&dev, &wkey, p.epsilon, weights.as_slice(), bias.as_slice(), sc.as_slice(), be.as_slice(), me.as_slice(), va.as_slice());
                        GPU_W_LOADED.with(|l| l.borrow_mut().insert(wtag));
                    }
                    let g = if p.groups == 0 { 1 } else { p.groups };
                    let oh = ((p.h_in + 2 * p.padding - p.kh) / p.stride) + 1;
                    let ow = ((p.w_in + 2 * p.padding - p.kw) / p.stride) + 1;
                    let b = bindings::planner::convbnreluworld::plan::convbnrelu_r(&dev, &wkey, p.cout, p.cin, p.h_in, p.w_in, p.kh, p.kw, p.stride, p.padding, g, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: (p.cout * oh * ow) as usize })
                }
                25 => {
                    let wkey = p.weight_path.clone();
                    let wtag = format!("25:{}", wkey);
                    if !GPU_W_LOADED.with(|l| l.borrow().contains(&wtag)) {
                        let weights = load_weights_file_cached(&p.weight_path);
                        let bias = load_weights_file_cached(&p.bias_path);
                        let sc = load_weights_file_cached(&p.scale_path);
                        let be = load_weights_file_cached(&p.beta_path);
                        let me = load_weights_file_cached(&p.mean_path);
                        let va = load_weights_file_cached(&p.var_path);
                        bindings::planner::convbnsiluworld::plan::convbnsilu_load_weights(&dev, &wkey, p.epsilon, weights.as_slice(), bias.as_slice(), sc.as_slice(), be.as_slice(), me.as_slice(), va.as_slice());
                        GPU_W_LOADED.with(|l| l.borrow_mut().insert(wtag));
                    }
                    let g = if p.groups == 0 { 1 } else { p.groups };
                    let oh = ((p.h_in + 2 * p.padding - p.kh) / p.stride) + 1;
                    let ow = ((p.w_in + 2 * p.padding - p.kw) / p.stride) + 1;
                    let b = bindings::planner::convbnsiluworld::plan::convbnsilu_r(&dev, &wkey, p.cout, p.cin, p.h_in, p.w_in, p.kh, p.kw, p.stride, p.padding, g, &inp.buf);
                    Some(GpuT { buf: Rc::new(b), len: (p.cout * oh * ow) as usize })
                }
                26 => {
                    // 08/12: Add + Relu na GPU (opsgpu binop op 4). Mesma junção do Add (5).
                    let key = (request_id, current_step);
                    let other = GPU_ADD_JOIN.with(|j| j.borrow_mut().remove(&key))
                        .or_else(|| add_branches.remove(&current_step).map(|h| gpu_upload(&dev, &h)));
                    match other {
                        Some(o) => Some(gpu_binop(&dev, 4, &o, &inp)),
                        None => {
                            GPU_ADD_JOIN.with(|j| j.borrow_mut().insert(key, inp.clone()));
                            None
                        }
                    }
                }
                    _ => unreachable!(),
                };
                let prof_ts_a = gpu_ts_mark(&dev); // 07/12
                let lane_us = t_step.elapsed().as_micros() as u64; // [T]
                prof_step_push(request_id, current_step, current_node.kernel_type, 2, prof_t_start, lane_us, in_len, out.as_ref().map(|o| o.len).unwrap_or(0), [0u64; 6]);
                prof_ts_attach(prof_ts_b, prof_ts_a);
                {
                    let log_linha = serde_json::json!({
                        "request": request_id,
                        "kernel_id": current_node.kernel_type,
                        "kernel_type": current_node.kernel_type,
                        "step": current_step,
                        "layer_name": current_node.name,
                        "next_steps": current_node.next_steps,
                        "call_idx": call_idx,
                        "ts_unix_ms": ts_unix_ms,
                        "dispatch": "gpu-resident",
                        "input_len": in_len,
                        "output_len": out.as_ref().map(|o| o.len).unwrap_or(0),
                        "timing_us": { "net_in": net_in_us, "deserialize": deserialize_us, "kernel_call": lane_us }
                    });
                    log_push(log_linha.to_string());
                }
                let Some(out) = out else { continue; }; // junção esperando os outros ramos
                if current_node.next_steps.is_empty() {
                    let prof_td = Instant::now();
                    final_output = gpu_download(&dev, &out);
                    prof_last_down(prof_td.elapsed().as_micros() as u64);
                    final_from_step = current_step;
                    reached_final = true;
                    break;
                }
                let resident = !gpu_resident_off();
                let mut on_gpu: Vec<u32> = Vec::new();
                let mut on_host: Vec<u32> = Vec::new();
                for &nxt in current_node.next_steps.iter() {
                    if resident && lane_eligible(graph, routing, input_img.model_id, nxt) {
                        on_gpu.push(nxt);
                    } else {
                        on_host.push(nxt);
                    }
                }
                if !on_gpu.is_empty() {
                    for nxt in on_gpu {
                        gpu_reg_put(request_id, current_step, nxt, out.clone());
                        queue.push_back((nxt, Vec::new(), current_step));
                    }
                }
                if !on_host.is_empty() {
                    let prof_td = Instant::now();
                    let host = gpu_download(&dev, &out);
                    prof_last_down(prof_td.elapsed().as_micros() as u64);
                    for nxt in on_host {
                        queue.push_back((nxt, host.clone(), current_step));
                    }
                }
                continue;
            }
            // Passo que não vai pela via (CPU, rede, Add com constante...) mas
            // cujo tensor está na GPU: baixa aqui.
            if let Some(t) = gpu_in {
                let prof_td = Instant::now();
                current_input = gpu_download(&group_device(), &t);
                prof_add_down(prof_td.elapsed().as_micros() as u64);
            }


            match dispatch_kt {
                1 => {
                    // 10/11 (4c): passo GPU local é tratado pela via residente
                    // antes do match; aqui nunca chega.
                    unreachable!("4c: tipo 1 na GPU vai pela via residente")
                },
                2 => {
                    // 10/11 (4c): passo GPU local é tratado pela via residente
                    // antes do match; aqui nunca chega.
                    unreachable!("4c: tipo 2 na GPU vai pela via residente")
                },
                3 => {
                    let data = bindings::planner::reluworld::plan::Data {
                        input: current_input.clone(),
                        output: vec![0.0f32; current_input.len()],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::reluworld::plan::relu(&data);
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                4 => {
                    // 10/11 (4c): passo GPU local é tratado pela via residente
                    // antes do match; aqui nunca chega.
                    unreachable!("4c: tipo 4 na GPU vai pela via residente")
                },
                5 => {
                    if !p.const_path.is_empty() {
                        let const_vec = load_weights_file_cached(&p.const_path);
                        let data = bindings::planner::addworld::plan::Data {
                            input: current_input.clone(),
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::addworld::plan::add(&current_input, const_vec.as_slice(), &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    } else if let Some(first_branch) = add_branches.remove(&current_step) {
                        vprintln!("Step {}: 2º ramo recebido! Somando buffers de tamanhos {} e {}...", current_step, first_branch.len(), current_input.len());
                        let data = bindings::planner::addworld::plan::Data {
                            input: current_input.clone(),
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::addworld::plan::add(&first_branch, &current_input, &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    } else {
                        vprintln!("Step {}: 1º ramo guardado no buffer. Aguardando outro ramo...", current_step);
                        add_branches.insert(current_step, current_input);
                        continue;
                    }
                },
                6 => {
                    // 10/11 (4c): passo GPU local é tratado pela via residente
                    // antes do match; aqui nunca chega.
                    unreachable!("4c: tipo 6 na GPU vai pela via residente")
                },
                7 => {
                    let data = bindings::planner::flattenworld::plan::Data {
                        input: current_input.clone(),
                        output: vec![],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::flattenworld::plan::flatten(&current_input, &data);
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                8 => {
                    // 10/11 (4c): passo GPU local é tratado pela via residente
                    // antes do match; aqui nunca chega.
                    unreachable!("4c: tipo 8 na GPU vai pela via residente")
                },
                9 => {
                    let data = bindings::planner::dropoutworld::plan::Data {
                        input: current_input.clone(),
                        output: vec![],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::dropoutworld::plan::dropout(&current_input, &data);
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                10 => {
                    let data = bindings::planner::sigmoidworld::plan::Data {
                        input: current_input.clone(),
                        output: vec![0.0f32; current_input.len()],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::sigmoidworld::plan::sigmoid(&data);
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                11 => {
                    if !p.const_path.is_empty() {
                        let const_vec = load_weights_file_cached(&p.const_path);
                        let data = bindings::planner::mulworld::plan::Data {
                            input: current_input.clone(),
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::mulworld::plan::mul(&current_input, const_vec.as_slice(), &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    } else if let Some(first_branch) = mul_branches.remove(&current_step) {
                        vprintln!("Step {}: 2º ramo recebido! Multiplicando buffers de tamanhos {} e {}...", current_step, first_branch.len(), current_input.len());
                        let data = bindings::planner::mulworld::plan::Data {
                            input: current_input.clone(),
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::mulworld::plan::mul(&first_branch, &current_input, &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    } else {
                        vprintln!("Step {}: 1º ramo guardado no buffer. Aguardando outro ramo...", current_step);
                        mul_branches.insert(current_step, current_input);
                        continue;
                    }
                },
                12 => {
                    let data = bindings::planner::siluworld::plan::Data {
                        input: current_input.clone(),
                        output: vec![0.0f32; current_input.len()],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::siluworld::plan::silu(&data);
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                13 => {
                    if current_node.output_routes.is_empty() {
                        panic!("Step {} (Split) sem output_routes — grafo desatualizado?", current_step);
                    }
                    let shape: Vec<u32> = p.input_shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect();
                    let sizes: Vec<u32> = match &p.split {
                        Some(s) => s.clone(),
                        None => {
                            let n = p.num_outputs.max(1);
                            let total = *shape.get(p.axis as usize).unwrap_or(&0);
                            assert_eq!(total % n, 0, "Split step {}: shape[axis]={} não divide igualmente em num_outputs={}", current_step, total, n);
                            vec![total / n; n as usize]
                        }
                    };
                    let data = bindings::planner::splitworld::plan::Data {
                        input: vec![],
                        output: vec![],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    let outputs = bindings::planner::splitworld::plan::split(&current_input, &shape, p.axis, &sizes, &data);
                    let out_len: usize = outputs.iter().map(|o| o.len()).sum();
                    {
                        let log_linha = serde_json::json!({
                            "request": request_id,
                            "kernel_id": 13u8,
                            "step": current_step,
                            "layer_name": current_node.name,
                            "dispatch": "local-split",
                            "output_routes": current_node.output_routes.iter().map(|r| (r.to_step, r.output_index)).collect::<Vec<_>>(),
                            "input_len": input_len,
                            "output_len": out_len,
                        });
                        log_push(log_linha.to_string());
                    }
                    for route in &current_node.output_routes {
                        let slice = outputs.get(route.output_index as usize).unwrap_or_else(|| {
                            panic!("Split step {}: output_routes aponta output_index {} mas o kernel só devolveu {} fatias", current_step, route.output_index, outputs.len())
                        });
                        queue.push_back((route.to_step, slice.clone(), current_step));
                    }
                    continue;
                },
                14 => {
                    if p.input_order.is_empty() {
                        panic!("Step {} (Concat) sem input_order nos params — grafo desatualizado?", current_step);
                    }
                    if p.input_order.iter().any(|e| e.is_const) {
                        panic!("Concat step {}: entrada constante no input_order ainda não é suportada por este dynamic_builder", current_step);
                    }
                    let expected = p.input_order.iter().filter(|e| !e.is_const).count();
                    {
                        let step_slots = concat_branches.entry(current_step).or_insert_with(HashMap::new);
                        step_slots.entry(origin_step).or_insert_with(VecDeque::new).push_back(current_input.clone());
                    }
                    let filled: usize = concat_branches.get(&current_step).map(|m| m.values().map(|v| v.len()).sum()).unwrap_or(0);
                    if filled < expected {
                        vprintln!("Step {}: ramo from_step={} guardado no Concat ({}/{}). Aguardando o resto...", current_step, origin_step, filled, expected);
                        continue;
                    }
                    let mut slots = concat_branches.remove(&current_step).unwrap();
                    let inputs: Vec<Vec<f32>> = p.input_order.iter().map(|e| {
                        let src_step = e.step.unwrap_or_else(|| panic!("Concat step {}: entrada sem step de origem", current_step));
                        slots.get_mut(&src_step).and_then(|dq| dq.pop_front())
                            .unwrap_or_else(|| panic!("Concat step {}: faltou o ramo do step {}", current_step, src_step))
                    }).collect();
                    let shapes: Vec<Vec<u32>> = p.input_order.iter()
                        .map(|e| e.shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect())
                        .collect();
                    let data = bindings::planner::concatworld::plan::Data {
                        input: vec![],
                        output: vec![],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::concatworld::plan::concat(&inputs, &shapes, p.axis, &data);
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                15 => {
                    let data = bindings::planner::reshapeworld::plan::Data {
                        input: current_input.clone(),
                        output: vec![],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::reshapeworld::plan::reshape(&current_input, &data);
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                16 => {
                    let shape: Vec<u32> = p.input_shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect();
                    let data = bindings::planner::transposeworld::plan::Data {
                        input: current_input.clone(),
                        output: vec![],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::transposeworld::plan::transpose(&current_input, &shape, &p.perm, &data);
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                17 => {
                    if !p.lhs_const_path.is_empty() {
                        let lhs_const = load_weights_file_cached(&p.lhs_const_path);
                        let lhs_shape: Vec<u32> = p.lhs_shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect();
                        let rhs_shape: Vec<u32> = p.rhs_shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect();
                        let data = bindings::planner::matmulworld::plan::Data {
                            input: vec![],
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::matmulworld::plan::matmul(lhs_const.as_slice(), &current_input, &lhs_shape, &rhs_shape, &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    } else if !p.rhs_const_path.is_empty() {
                        let rhs_const = load_weights_file_cached(&p.rhs_const_path);
                        let lhs_shape: Vec<u32> = p.lhs_shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect();
                        let rhs_shape: Vec<u32> = p.rhs_shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect();
                        let data = bindings::planner::matmulworld::plan::Data {
                            input: vec![],
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::matmulworld::plan::matmul(&current_input, rhs_const.as_slice(), &lhs_shape, &rhs_shape, &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    } else {
                        let lhs_step = p.lhs_step.unwrap_or_else(|| panic!("Step {}: MatMul sem params.lhs_step — grafo desatualizado?", current_step));
                        let rhs_step = p.rhs_step.unwrap_or_else(|| panic!("Step {}: MatMul sem params.rhs_step — grafo desatualizado?", current_step));
                        if lhs_step == rhs_step {
                            panic!("Step {}: MatMul com lhs_step == rhs_step ({}) não é suportado por este dynamic_builder (precisaria de fila por origem, como o Concat) — caso raro, avise se ocorrer de verdade.", current_step, lhs_step);
                        }

                        {
                            let step_slots = matmul_branches.entry(current_step).or_insert_with(HashMap::new);
                            step_slots.insert(origin_step, current_input.clone());
                        }

                        let ready = matmul_branches.get(&current_step)
                            .map(|m| m.contains_key(&lhs_step) && m.contains_key(&rhs_step))
                            .unwrap_or(false);

                        if !ready {
                            vprintln!("Step {}: ramo from_step={} guardado no MatMul (lhs_step={}, rhs_step={}). Aguardando o resto...", current_step, origin_step, lhs_step, rhs_step);
                            continue;
                        }

                        let mut slots = matmul_branches.remove(&current_step).unwrap();
                        let lhs_vec = slots.remove(&lhs_step).unwrap();
                        let rhs_vec = slots.remove(&rhs_step).unwrap();

                        let lhs_shape: Vec<u32> = p.lhs_shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect();
                        let rhs_shape: Vec<u32> = p.rhs_shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect();
                        let data = bindings::planner::matmulworld::plan::Data {
                            input: vec![],
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::matmulworld::plan::matmul(&lhs_vec, &rhs_vec, &lhs_shape, &rhs_shape, &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    }
                },
                18 => {
                    let data = bindings::planner::resizeworld::plan::Data {
                        input: current_input.clone(),
                        output: vec![],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::resizeworld::plan::resize(
                        &current_input, p.channels, p.h_in, p.w_in, p.scale_h, p.scale_w, &data,
                    );
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                19 => {
                    let shape: Vec<u32> = p.input_shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect();
                    let starts: Vec<i32> = p.starts.iter().map(|&v| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32).collect();
                    let ends: Vec<i32> = p.ends.iter().map(|&v| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32).collect();
                    let steps: Vec<i32> = p.steps.iter().map(|&v| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32).collect();
                    let data = bindings::planner::sliceworld::plan::Data {
                        input: current_input.clone(),
                        output: vec![],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::sliceworld::plan::slice(&current_input, &shape, &starts, &ends, &p.axes, &steps, &data);
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                20 => {
                    if !p.const_path.is_empty() {
                        let const_vec = load_weights_file_cached(&p.const_path);
                        let (a, b): (&[f32], &[f32]) = if p.const_is_first {
                            (const_vec.as_slice(), current_input.as_slice())
                        } else {
                            (current_input.as_slice(), const_vec.as_slice())
                        };
                        let data = bindings::planner::subworld::plan::Data {
                            input: current_input.clone(),
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::subworld::plan::sub(a, b, &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    } else {
                        // tensor x tensor. Sub NÃO é comutativo: lhs_step/rhs_step
                        // (gravados pelo onnx_to_dfg.py a partir do producer real de
                        // node.input[0]/node.input[1]) dizem qual ramo é `a` e qual é `b`
                        // — join por (step, origin_step), igual ao MatMul (17), não por
                        // ordem de chegada. Sem esses campos (DFG antigo) cai no
                        // comportamento anterior (1º a chegar = `a`) com aviso.
                        let pair: Option<(Vec<f32>, Vec<f32>)> = match (p.lhs_step, p.rhs_step) {
                            (Some(lhs_step), Some(rhs_step)) if lhs_step == rhs_step => {
                                Some((current_input.clone(), current_input.clone()))
                            }
                            (Some(lhs_step), Some(rhs_step)) => {
                                let ready = {
                                    let slots = sub_slots.entry(current_step).or_insert_with(HashMap::new);
                                    slots.insert(origin_step, current_input.clone());
                                    slots.contains_key(&lhs_step) && slots.contains_key(&rhs_step)
                                };
                                if ready {
                                    let mut slots = sub_slots.remove(&current_step).unwrap();
                                    let a = slots.remove(&lhs_step).unwrap();
                                    let b = slots.remove(&rhs_step).unwrap();
                                    Some((a, b))
                                } else {
                                    vprintln!("Step {}: ramo from_step={} guardado no Sub (lhs_step={}, rhs_step={}). Aguardando o resto...", current_step, origin_step, lhs_step, rhs_step);
                                    None
                                }
                            }
                            _ => {
                                if let Some(first_branch) = sub_branches.remove(&current_step) {
                                    println!("[AVISO] Step {}: Sub tensor x tensor sem lhs_step/rhs_step no DFG — usando ordem de chegada (pode inverter o sinal/razão). Regere o DFG com o onnx_to_dfg.py atual.", current_step);
                                    Some((first_branch, current_input.clone()))
                                } else {
                                    sub_branches.insert(current_step, current_input.clone());
                                    None
                                }
                            }
                        };
                        let (a, b) = match pair {
                            Some(ab) => ab,
                            None => {
                                vprintln!("Step {}: 1º ramo guardado no buffer. Aguardando outro ramo...", current_step);
                                continue;
                            }
                        };
                        vprintln!("Step {}: Subtraindo buffers de tamanhos {} e {}...", current_step, a.len(), b.len());
                        let data = bindings::planner::subworld::plan::Data {
                            input: current_input.clone(),
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::subworld::plan::sub(&a, &b, &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    }
                },
                21 => {
                    if !p.const_path.is_empty() {
                        let const_vec = load_weights_file_cached(&p.const_path);
                        let (a, b): (&[f32], &[f32]) = if p.const_is_first {
                            (const_vec.as_slice(), current_input.as_slice())
                        } else {
                            (current_input.as_slice(), const_vec.as_slice())
                        };
                        let data = bindings::planner::divworld::plan::Data {
                            input: current_input.clone(),
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::divworld::plan::div(a, b, &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    } else {
                        // tensor x tensor. Div NÃO é comutativo: lhs_step/rhs_step
                        // (gravados pelo onnx_to_dfg.py a partir do producer real de
                        // node.input[0]/node.input[1]) dizem qual ramo é `a` e qual é `b`
                        // — join por (step, origin_step), igual ao MatMul (17), não por
                        // ordem de chegada. Sem esses campos (DFG antigo) cai no
                        // comportamento anterior (1º a chegar = `a`) com aviso.
                        let pair: Option<(Vec<f32>, Vec<f32>)> = match (p.lhs_step, p.rhs_step) {
                            (Some(lhs_step), Some(rhs_step)) if lhs_step == rhs_step => {
                                Some((current_input.clone(), current_input.clone()))
                            }
                            (Some(lhs_step), Some(rhs_step)) => {
                                let ready = {
                                    let slots = div_slots.entry(current_step).or_insert_with(HashMap::new);
                                    slots.insert(origin_step, current_input.clone());
                                    slots.contains_key(&lhs_step) && slots.contains_key(&rhs_step)
                                };
                                if ready {
                                    let mut slots = div_slots.remove(&current_step).unwrap();
                                    let a = slots.remove(&lhs_step).unwrap();
                                    let b = slots.remove(&rhs_step).unwrap();
                                    Some((a, b))
                                } else {
                                    vprintln!("Step {}: ramo from_step={} guardado no Div (lhs_step={}, rhs_step={}). Aguardando o resto...", current_step, origin_step, lhs_step, rhs_step);
                                    None
                                }
                            }
                            _ => {
                                if let Some(first_branch) = div_branches.remove(&current_step) {
                                    println!("[AVISO] Step {}: Div tensor x tensor sem lhs_step/rhs_step no DFG — usando ordem de chegada (pode inverter o sinal/razão). Regere o DFG com o onnx_to_dfg.py atual.", current_step);
                                    Some((first_branch, current_input.clone()))
                                } else {
                                    div_branches.insert(current_step, current_input.clone());
                                    None
                                }
                            }
                        };
                        let (a, b) = match pair {
                            Some(ab) => ab,
                            None => {
                                vprintln!("Step {}: 1º ramo guardado no buffer. Aguardando outro ramo...", current_step);
                                continue;
                            }
                        };
                        vprintln!("Step {}: Dividindo buffers de tamanhos {} e {}...", current_step, a.len(), b.len());
                        let data = bindings::planner::divworld::plan::Data {
                            input: current_input.clone(),
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::divworld::plan::div(&a, &b, &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    }
                },
                22 => {
                    let shape: Vec<u32> = p.input_shape.iter().map(|&d| if d > 0 { d as u32 } else { 1 }).collect();
                    let data = bindings::planner::softmaxworld::plan::Data {
                        input: current_input.clone(),
                        output: vec![],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: vec![],
                        from_step: origin_step,
                    model_id: input_img.model_id,
                    };
                    prof_call_t0();
                    let res = bindings::planner::softmaxworld::plan::softmax(&current_input, &shape, p.axis, &data);
                    prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                },
                23 => {
                    // 10/11 (4c): passo GPU local é tratado pela via residente
                    // antes do match; aqui nunca chega.
                    unreachable!("4c: tipo 23 na GPU vai pela via residente")
                },
                24 => {
                    // 10/11 (4c): passo GPU local é tratado pela via residente
                    // antes do match; aqui nunca chega.
                    unreachable!("4c: tipo 24 na GPU vai pela via residente")
                },
                25 => {
                    // 10/11 (4c): passo GPU local é tratado pela via residente
                    // antes do match; aqui nunca chega.
                    unreachable!("4c: tipo 25 na GPU vai pela via residente")
                },
                26 => {
                    if let Some(first_branch) = add_branches.remove(&current_step) {
                        vprintln!("Step {}: 2º ramo recebido (addrelu)! Somando buffers de tamanhos {} e {}...", current_step, first_branch.len(), current_input.len());
                        let data = bindings::planner::addreluworld::plan::Data {
                            input: current_input.clone(),
                            output: vec![],
                            reply_to: reply_to.clone(),
                            current_kernel: current_step,
                            request: request_id,
                            kernels: vec![],
                            from_step: origin_step,
                        model_id: input_img.model_id,
                        };
                        prof_call_t0();
                    let res = bindings::planner::addreluworld::plan::addrelu(&first_branch, &current_input, &data);
                        prof_call_end(&res.kernels, res.input.len(), res.output.len());
                    computed_output = res.output;
                    } else {
                        vprintln!("Step {}: 1º ramo guardado no buffer (addrelu). Aguardando outro ramo...", current_step);
                        add_branches.insert(current_step, current_input);
                        continue;
                    }
                },
                _ => {
                    // Kernel não incluído neste binário (ou passo de outro nó
                    // pela rota por camada): despacha por rede.
                    let t_route = Instant::now(); // [T]
                    let route_kind = if step_dest.is_some() { "step" } else { "type" };
                    let target_address = match &step_dest {
                        Some(d) => d.clone(),
                        None => routing.table.get(&current_node.kernel_type)
                            .cloned()
                            .unwrap_or_else(|| panic!(
                                "Kernel tipo {} não está neste nó nem na routing_table",
                                current_node.kernel_type
                            )),
                    };

                    // 09/11: outros passos na fila com o MESMO tensor (mesma
                    // origem) e o MESMO destino vão juntos neste envio.
                    let mut merged_steps: Vec<u32> = Vec::new();
                    let mut i_q = 0;
                    while i_q < queue.len() {
                        let same = {
                            let (s2, t2, o2) = &queue[i_q];
                            *o2 == origin_step && t2.len() == current_input.len() && *t2 == current_input
                                && remote_dest_for(routing, graph, input_img.model_id, *s2).as_deref() == Some(target_address.as_str())
                        };
                        if same {
                            let (s2, _, _) = queue.remove(i_q).unwrap();
                            merged_steps.push(s2);
                        } else {
                            i_q += 1;
                        }
                    }

                    vprintln!(
                        "Step {} (tipo {}) não está neste nó — despachando para {}...",
                        current_step, current_node.kernel_type, target_address
                    );

                    let payload_data = WitData {
                        input: vec![],
                        output: vec![],
                        reply_to: reply_to.clone(),
                        current_kernel: current_step,
                        request: request_id,
                        kernels: encode_extra_steps(&merged_steps),
                        from_step: origin_step,
                        model_id: input_img.model_id,
                    };

                    let t_ser = Instant::now(); // [T]
                    let response_payload = encode_frame(&payload_data, &current_input);
                    // Quadro completo (u32 BE + conteúdo) para uma escrita só.
                    let mut frame = Vec::with_capacity(4 + response_payload.len());
                    frame.extend_from_slice(&(response_payload.len() as u32).to_be_bytes());
                    frame.extend_from_slice(&response_payload);
                    drop(response_payload);
                    let serialize_us = t_ser.elapsed().as_micros() as u64; // [T]
                    let sent_bytes = frame.len() - 4; // [T]

                    let st = send_frame(&target_address, &frame)?;
                    let connect_us = st.connect_us; // [T]
                    let write_us = st.write_us; // [T]
                    let ack_wait_us = st.ack_us; // [T]

                    let step_total_us = t_step.elapsed().as_micros() as u64; // [T]

                    { // [T]
                        let log_linha = serde_json::json!({
                            "request": request_id,
                            "kernel_id": current_node.kernel_type,
                            "kernel_type": current_node.kernel_type,
                            "step": current_step,
                            "layer_name": current_node.name,
                            "next_steps": current_node.next_steps,
                            "call_idx": call_idx,
                            "ts_unix_ms": ts_unix_ms,
                            "dispatch": "network",
                            "route": route_kind,
                            "dest": target_address,
                            "merged_steps": merged_steps,
                            "input_len": input_len,
                            "sent_bytes": sent_bytes,
                            "conn_reused": st.reused,
                            "conn_retried": st.retried,
                            "timing_us": {
                                "net_in": net_in_us,
                                "deserialize": deserialize_us,
                                "routing_load": t_route.elapsed().as_micros() as u64,
                                "connect": connect_us,
                                "serialize": serialize_us,
                                "write": write_us,
                                "ack_wait": ack_wait_us,
                                "step_total": step_total_us
                            }
                        });
                        log_push(log_linha.to_string());
                    } // [T]
                    prof_step_push(request_id, current_step, current_node.kernel_type, 3, prof_t_start, step_total_us, input_len, 0, [sent_bytes as u64, serialize_us, connect_us, write_us, ack_wait_us, t_route.elapsed().as_micros() as u64]); // 07/12

                    continue;
                },
            }

            let step_total_us = t_step.elapsed().as_micros() as u64; // [T]
            let output_len = computed_output.len(); // [T]
            let is_local = LOCAL_KERNELS.contains(&current_node.kernel_type); // [T]
            prof_step_push(request_id, current_step, current_node.kernel_type, 1, prof_t_start, step_total_us, input_len, output_len, [0u64; 6]); // 07/12

            {
                let log_linha = serde_json::json!({
                    "request": request_id,
                    "kernel_id": current_node.kernel_type,
                    "kernel_type": current_node.kernel_type,
                    "step": current_step,
                    "layer_name": current_node.name,
                    "next_steps": current_node.next_steps,
                    "call_idx": call_idx, // [T]
                    "ts_unix_ms": ts_unix_ms, // [T]
                    "dispatch": if is_local { "local" } else { "network" }, // [T]
                    "input_len": input_len, // [T]
                    "output_len": output_len, // [T]
                    "timing_us": { // [T]
                        "net_in": net_in_us,
                        "deserialize": deserialize_us,
                        "kernel_call": step_total_us
                    }
                });
                log_push(log_linha.to_string());
            }

            if current_node.next_steps.is_empty() {
                vprintln!("Fim da rede alcançado localmente no Step {}! Saída com {} elementos.", current_step, computed_output.len());
                final_output = computed_output;
                final_from_step = current_step;
                reached_final = true;
                break;
            } else {
                // A4: o último sucessor recebe o tensor por movimento; só os
                // anteriores (ramificação, ex.: Add dos ResNets) recebem cópia.
                let n_next = current_node.next_steps.len();
                let mut out_opt = Some(computed_output);
                for (i_next, &nxt) in current_node.next_steps.iter().enumerate() {
                    let v = if i_next + 1 == n_next { out_opt.take().unwrap() } else { out_opt.as_ref().unwrap().clone() };
                    queue.push_back((nxt, v, current_step));
                }
            }
        }

        let prof_t_steps_end = prof_now(); // 07/12
        // Ramo(s) ainda esperando o par: guarda para a próxima conexão desta request.
        let leftover = JoinState {
            add_branches,
            mul_branches,
            concat_branches,
            matmul_branches,
            sub_branches,
            div_branches,
            sub_slots,
            div_slots,
        };
        if !leftover.is_empty() {
            pending_joins.insert(request_id, leftover);
        }

        // Só devolve pro cliente se a rede terminou DENTRO deste nó. Se tudo
        // que restava foi despachado por rede, quem responde é o nó remoto.
        let mut prof_rep = [0u64; 4]; // 07/12: bytes, serializa, connect, write
        if reached_final {
            let final_data = WitData {
                input: vec![],
                output: vec![],
                reply_to: reply_to.clone(),
                current_kernel: 0,
                request: request_id,
                kernels: vec![],
                from_step: final_from_step,
                model_id: input_img.model_id,
            };

            let prof_tc = Instant::now();
            let mut next_stream = TcpStream::connect(&reply_to)?;
            prof_rep[2] = prof_tc.elapsed().as_micros() as u64;
            let prof_ts = Instant::now();
            let response_payload = encode_frame(&final_data, &final_output);
            prof_rep[1] = prof_ts.elapsed().as_micros() as u64;
            let resp_len = response_payload.len() as u32;
            prof_rep[0] = resp_len as u64 + 4;
            let prof_tw = Instant::now();
            next_stream.write_all(&resp_len.to_be_bytes())?;
            next_stream.write_all(&response_payload)?;
            next_stream.flush()?;
            prof_rep[3] = prof_tw.elapsed().as_micros() as u64;
        }

        prof_req_push(request_id, input_img.model_id, prof_t_hdr, prof_t_read, prof_t_dec, prof_bytes_in, prof_t_steps_end, prof_rep, reached_final); // 07/12
        break;
    }

    vprintln!("Conexão finalizada com o cliente.");
    Ok(())
}

impl bindings::exports::wasi::cli::run::Guest for Component {
    fn run() -> Result<(), ()> {
        let args: Vec<String> = env::args().collect();
        let port = args.get(1).map(|s| s.as_str()).unwrap_or("8080");
        let ip = args.get(2).map(|s| s.as_str()).unwrap_or("0.0.0.0");
        let bind_addr = format!("{}:{}", ip, port);
        let listener = TcpListener::bind(&bind_addr).expect(&format!("Não conseguiu abrir a porta {}", port));
        // 09/11: endereço público = o da caixa de entrada (porta interna − 10000).
        let public_port: u32 = port.parse::<u32>().map(|p| if p >= 20000 { p - 10000 } else { p }).unwrap_or(0);
        SELF_ADDR.with(|a| *a.borrow_mut() = format!("{}:{}", ip, public_port));

        // Grafos de TODOS os modelos cadastrados em models.json, carregados
        // uma vez no boot do processo (antes: um único "resnet18DFG.json"
        // fixo, compartilhado por qualquer request/modelo — ver
        // claude/project-state.md). Cada request escolhe o grafo certo via
        // input_img.model_id dentro de handle_client.
        let graphs: HashMap<u32, ModelGraph> = load_all_model_graphs();

        let routing: RoutingTable = read_json_file("routing_table.json").unwrap_or_else(|e| panic!("Erro ao ler routing_table.json: {}", e));
        // A2: um arquivo de log por grupo (porta).
        LOG_PATH.with(|p| *p.borrow_mut() = format!("receiver_logs_{}.jsonl", port));
        PROF_PORT.with(|p| *p.borrow_mut() = port.to_string()); // 07/12
        gpu_boot_perfil(); // 08/12: perfil da placa

        println!("Listening on {}", bind_addr);

        let mut init = 0;
        let mut pending_joins: HashMap<u32, JoinState> = HashMap::new();
        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    vprintln!("Nova conexão recebida!");
                    if let Err(e) = handle_client(stream, &mut init, &graphs, &routing, &mut pending_joins) {
                        eprintln!("Error handling client: {:?}", e);
                    }
                }
                Err(e) => {
                    eprintln!("Connection failed: {:?}", e);
                }
            }
            vprintln!("Waiting for a new request...");
        }
        Ok(())
    }
}
