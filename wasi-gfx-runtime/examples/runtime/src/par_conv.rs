// ===== par_conv.rs (09/12) ===================================================
// Convolução de CPU em vários núcleos SEM threads dentro do WASM (opção C).
//
// Componentes WASI p2 não têm memória compartilhada nem criação de threads.
// Em vez disso, o runtime:
//   1. implementa as 4 interfaces de conv (conv, convbn, convbnrelu,
//      convbnsilu) que o grupo importa quando é montado com WASMORCH_PAR_CONV=1
//      (o build_custom.py deixa esses kernels de CPU fora da composição);
//   2. mantém N trabalhadores (threads nativas), cada um com o seu Store e uma
//      cópia ISOLADA dos mesmos componentes de kernel (.wasm de kernel/);
//   3. reparte cada camada por canais de saída (grupos inteiros quando
//      groups > 1), manda uma fatia a cada trabalhador e concatena as saídas
//      (layout [c][h][w]: fatias de canais são blocos contíguos).
// Cada fatia é uma chamada normal do kernel (mesma interface, c_out menor):
// o código dos kernels não muda. Camadas pequenas vão inteiras para um
// trabalhador só (dividir custaria mais que calcular).
//
// Variáveis de ambiente (herdadas do sys):
//   WASMORCH_PAR_CONV=1   liga (sem ela, nada disto é usado)
//   WASMORCH_PAR_DIR      pasta resnet/components/kernel (padrão: ../components/kernel)
//   WASMORCH_PAR_N        força o número de trabalhadores (sem ela: perfis_cpu.tsv,
//                         medido uma vez por modelo de CPU, ver calibrar())
//
// 09/12: medido no Core 5 210H (12 lógicos, núcleos P/E): uma fatia igual por
// trabalhador (esta versão) com N=4 foi o melhor (R18F2 170 -> 98 ms). Uma
// fila com várias fatias por trabalhador (v2) ficou PIOR em todos os N: cada
// fatia copia a entrada inteira e refaz o painel im2col; o limite hoje são as
// cópias (pesos e entrada atravessam a fronteira do componente a cada chamada).
use std::collections::HashMap;
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, Result};
use wasmtime::component::{Component, HasData, Linker, ResourceTable};
use wasmtime::{Config, Engine, Store};
use wasmtime_wasi::{WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

mod bind {
    wasmtime::component::bindgen!({ path: "wit_par", world: "host" });
}
mod w_conv {
    wasmtime::component::bindgen!({ path: "wit_par", world: "w-conv" });
}
mod w_convbn {
    wasmtime::component::bindgen!({ path: "wit_par", world: "w-convbn" });
}
mod w_convbnrelu {
    wasmtime::component::bindgen!({ path: "wit_par", world: "w-convbnrelu" });
}
mod w_convbnsilu {
    wasmtime::component::bindgen!({ path: "wit_par", world: "w-convbnsilu" });
}
// 13/12: tipo 27 (conv+BN+SiLU+soma do resíduo) também em paralelo. Cada
// trabalhador recebe a sua fatia de canais da entrada do resíduo (blocos
// contíguos no layout [c][h][w]) e a soma é feita DENTRO do kernel (.wasm).
mod w_convbnsiluadd {
    wasmtime::component::bindgen!({ path: "wit_par", world: "w-convbnsiluadd" });
}
// 13/12: camada densa (tipo 8) repartida por linhas de saída (cada trabalhador
// guarda só as SUAS linhas de pesos, uma vez; a entrada é um vetor pequeno).
mod w_gemm {
    wasmtime::component::bindgen!({ path: "wit_par", world: "w-gemm" });
}

// 13/12 (residentes v2): soma, soma+ReLU e maxpool também nos trabalhadores, para
// o tensor não voltar ao grupo entre uma conv e outra.
mod w_add {
    wasmtime::component::bindgen!({ path: "wit_par", world: "w-add" });
}
mod w_addrelu {
    wasmtime::component::bindgen!({ path: "wit_par", world: "w-addrelu" });
}
mod w_maxpool {
    wasmtime::component::bindgen!({ path: "wit_par", world: "w-maxpool" });
}
// 13/12 (residentes v3, YOLO)
mod w_sigmoid { wasmtime::component::bindgen!({ path: "wit_par", world: "w-sigmoid" }); }
mod w_mul { wasmtime::component::bindgen!({ path: "wit_par", world: "w-mul" }); }
mod w_concat { wasmtime::component::bindgen!({ path: "wit_par", world: "w-concat" }); }
mod w_transpose { wasmtime::component::bindgen!({ path: "wit_par", world: "w-transpose" }); }
mod w_resize { wasmtime::component::bindgen!({ path: "wit_par", world: "w-resize" }); }

/// 13/12 (v3): operação inteira num trabalhador só (argumentos próprios).
enum Extra {
    Mul { a: Arc<Vec<f32>>, b: Arc<Vec<f32>> },
    Concat { inputs: Vec<Arc<Vec<f32>>>, shapes: Vec<Vec<u32>>, axis: u32 },
    Transpose { x: Arc<Vec<f32>>, shape: Vec<u32>, perm: Vec<u32> },
    Resize { x: Arc<Vec<f32>>, c: u32, h: u32, w: u32, sh: f32, sw: f32 },
}

/// Abaixo disso (elementos) a soma/maxpool não divide: um trabalhador só.
const ELEM_MIN: usize = 1 << 16;

/// Abaixo disso (multiplica-somas da camada) não divide: um trabalhador só.
const PAR_MIN_MACS: u64 = 4_000_000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Conv,
    ConvBn,
    ConvBnRelu,
    ConvBnSilu,
    ConvBnSiluAdd,
    Gemm,
    Add,
    AddRelu,
    MaxPool,
    Sigmoid,
    Single,
}

/// Uma fatia de camada para um trabalhador.
struct Job {
    kind: Kind,
    p: [u32; 9], // c_out, c_in, h_in, w_in, kh, kw, stride, padding, groups
    eps: f32,
    weights: Arc<Vec<f32>>, // camada inteira, compartilhada (sem cópia no runtime)
    w_rng: (usize, usize),   // fatia de pesos deste trabalhador
    bias: Vec<f32>,
    bn: [Vec<f32>; 4], // scale, beta, mean, var (vazios = sem BN)
    input: Arc<Vec<f32>>,
    in_off: usize,
    in_len: usize,
    out_len: usize,
    // 13/12: + tempos do trabalhador (µs): cópia da entrada, chamada do kernel
    reply: mpsc::Sender<(usize, Result<Vec<f32>>, u64, u64)>,
    idx: usize,
    // 10/12: Some(chave) = caminho com pesos guardados no trabalhador: na 1ª vez
    // o trabalhador chama load-weights(chave, sua fatia) no kernel; depois só
    // <kernel>-w(chave, entrada). Os pesos não atravessam mais a cada chamada.
    wkey: Option<String>,
    // 13/12: resíduo (tipo 27): tensor inteiro compartilhado + fatia deste trabalhador
    res: Option<(Arc<Vec<f32>>, usize, usize)>,
    // 13/12: divisão por pixels (faixa de linhas de saída). O trabalhador monta a
    // SUA entrada (linhas necessárias + borda de zeros explícita) a partir do
    // tensor inteiro, e o kernel roda com padding 0 só na sua faixa: o painel
    // im2col deixa de ser montado inteiro por todos os trabalhadores.
    px: Option<Px>,
    // 13/12 (v3): Some = operação inteira com argumentos próprios (Kind::Single)
    extra: Option<Extra>,
}

#[derive(Clone, Copy)]
struct Px {
    ci: usize,
    h: usize,
    w: usize,
    pad: usize,
    iy0: i64,     // 1ª linha de entrada (pode ser negativa: borda)
    rows: usize,  // linhas de entrada da faixa (com borda)
    r0: usize,    // 1ª linha de saída da faixa
    nr: usize,    // linhas de saída da faixa
    oh: usize,
    ow: usize,
}

/// Entrada da faixa: [ci][rows][w + 2*pad], zeros fora da imagem.
fn px_input(full: &[f32], x: &Px) -> Vec<f32> {
    let wp = x.w + 2 * x.pad;
    let mut v = vec![0.0f32; x.ci * x.rows * wp];
    for c in 0..x.ci {
        for r in 0..x.rows {
            let iy = x.iy0 + r as i64;
            if iy >= 0 && (iy as usize) < x.h {
                let src = c * x.h * x.w + iy as usize * x.w;
                let dst = c * x.rows * wp + r * wp + x.pad;
                v[dst..dst + x.w].copy_from_slice(&full[src..src + x.w]);
            }
        }
    }
    v
}

/// Resíduo da faixa: [co][nr][ow] tirado de [co][oh][ow].
fn px_res(full: &[f32], co: usize, x: &Px) -> Vec<f32> {
    let mut v = Vec::with_capacity(co * x.nr * x.ow);
    for c in 0..co {
        let a = c * x.oh * x.ow + x.r0 * x.ow;
        v.extend_from_slice(&full[a..a + x.nr * x.ow]);
    }
    v
}

struct WState {
    table: ResourceTable,
    wasi: WasiCtx,
}
impl WasiView for WState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView { ctx: &mut self.wasi, table: &mut self.table }
    }
}

struct Pool {
    tx: Vec<Mutex<mpsc::Sender<Job>>>,
}

static POOL: OnceLock<Pool> = OnceLock::new();

pub fn enabled() -> bool {
    std::env::var("WASMORCH_PAR_CONV").map(|v| v == "1").unwrap_or(false)
}

fn logicos() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Trabalhadores usados por camada: WASMORCH_PAR_N, senão o perfil da CPU
/// (perfis_cpu.tsv, medido uma vez por modelo de CPU), senão calibra agora.
static PAR_N: OnceLock<usize> = OnceLock::new();
fn par_n() -> usize {
    *PAR_N.get_or_init(|| {
        if let Some(n) = std::env::var("WASMORCH_PAR_N").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 1) {
            eprintln!("[PAR] WASMORCH_PAR_N={} (perfil ignorado)", n);
            return n.min(logicos());
        }
        let cpu = cpu_nome();
        if let Some(n) = perfil_ler(&cpu) {
            eprintln!("[PAR] perfil da CPU '{}': {} trabalhadores", cpu, n);
            return n.min(logicos());
        }
        match calibrar(&cpu) {
            Ok(n) => n,
            Err(e) => {
                let n = logicos().div_ceil(2).clamp(1, 4);
                eprintln!("[PAR] calibração falhou ({:#}); usando {}", e, n);
                n
            }
        }
    })
}

// ---- perfil da CPU (09/12): mesmo espírito do perfis_gpu.json -------------
const PERFIL_CPU: &str = "perfis_cpu.tsv";
const PERFIL_CPU_VERSAO: u64 = 3; // 13/12: trabalhadores fixos em núcleos + fatias por velocidade
/// "Um passo antes do limite": o menor N cujo tempo fica a até isso do melhor.
const PERFIL_FOLGA: f64 = 1.05;

fn cpu_nome() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| t.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split(':').nth(1)).map(|s| s.trim().to_string()))
        .unwrap_or_else(|| format!("{}-{}", std::env::consts::ARCH, logicos()))
}

fn perfil_ler(cpu: &str) -> Option<usize> {
    let t = std::fs::read_to_string(PERFIL_CPU).ok()?;
    // formato simples, uma linha por CPU: "<nome>"\t<versao>\t<par_n>\t<logicos>
    for l in t.lines() {
        let c: Vec<&str> = l.split('\t').collect();
        if c.len() >= 4 && c[0] == cpu && c[1].parse::<u64>().ok() == Some(PERFIL_CPU_VERSAO) && c[3].parse::<usize>().ok() == Some(logicos()) {
            return c[2].parse::<usize>().ok().filter(|&n| n >= 1);
        }
    }
    None
}

fn perfil_gravar(cpu: &str, n: usize, tempos: &[(usize, f64)]) {
    let antigo = std::fs::read_to_string(PERFIL_CPU).unwrap_or_default();
    let mut linhas: Vec<String> = antigo.lines().filter(|l| !l.starts_with(&format!("{}\t", cpu)) && !l.trim().is_empty()).map(|s| s.to_string()).collect();
    let ts: Vec<String> = tempos.iter().map(|(k, t)| format!("{}:{:.2}", k, t)).collect();
    linhas.push(format!("{}\t{}\t{}\t{}\t{}", cpu, PERFIL_CPU_VERSAO, n, logicos(), ts.join(",")));
    let tmp = format!("{}.tmp", PERFIL_CPU);
    if std::fs::write(&tmp, linhas.join("\n") + "\n").is_ok() {
        let _ = std::fs::rename(&tmp, PERFIL_CPU);
    }
}

/// Mede camadas típicas (3x3: 64->64 em 56x56, 256->256 em 14x14, 512->512 em
/// 7x7) com N = 1, 2, 3, 4, 6, 8, 12, 16, ... até os núcleos lógicos e escolhe o
/// menor N a até PERFIL_FOLGA do melhor tempo. Roda uma vez por modelo de CPU.
fn calibrar(cpu: &str) -> Result<usize> {
    let max = logicos();
    let mut ns: Vec<usize> = vec![1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128].into_iter().filter(|&n| n <= max).collect();
    if *ns.last().unwrap() != max {
        ns.push(max);
    }
    eprintln!("[PAR] calibrando a CPU '{}' ({} núcleos lógicos), N = {:?}...", cpu, max, ns);
    let t0 = std::time::Instant::now();
    let camadas: [(u32, u32); 3] = [(64, 56), (256, 14), (512, 7)];
    let mut dados = Vec::new();
    let mut sem = 12345u32;
    let mut rnd = move || { sem = sem.wrapping_mul(1103515245).wrapping_add(12345); ((sem >> 8) & 0xffff) as f32 / 32768.0 - 1.0 };
    for &(c, hw) in camadas.iter() {
        let w: Arc<Vec<f32>> = Arc::new((0..(c * c * 9) as usize).map(|_| rnd() * 0.05).collect());
        let x: Vec<f32> = (0..(c * hw * hw) as usize).map(|_| rnd()).collect();
        dados.push((c, hw, w, x));
    }
    let mut tempos = Vec::new();
    for &n in ns.iter() {
        let mut amostras = Vec::new();
        for rep in 0..6 {
            let t = std::time::Instant::now();
            for (c, hw, w, x) in dados.iter() {
                // 10/12: mesmo caminho das camadas reais (pesos guardados no
                // trabalhador; a 1ª repetição, descartada, faz o load-weights)
                let id = format!("calib:{}x{}", c, hw);
                run_layer_n(Kind::Conv, [*c, *c, *hw, *hw, 3, 3, 1, 1, 1], 0.0, Arc::clone(w), Vec::new(), [vec![], vec![], vec![], vec![]], Arc::new(x.clone()), n, Some(&id), None)?;
            }
            if rep > 0 {
                amostras.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        amostras.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = amostras[amostras.len() / 2];
        eprintln!("[PAR]   N={:>3}: {:.2} ms", n, med);
        tempos.push((n, med));
    }
    let melhor = tempos.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
    let n = tempos.iter().find(|x| x.1 <= melhor * PERFIL_FOLGA).map(|x| x.0).unwrap_or(1);
    perfil_gravar(cpu, n, &tempos);
    eprintln!("[PAR] escolhido N={} (melhor {:.2} ms; folga {:.0}%) em {} ms; gravado em {}", n, melhor, (PERFIL_FOLGA - 1.0) * 100.0, t0.elapsed().as_millis(), PERFIL_CPU);
    Ok(n)
}

// ===== 13/12f: núcleos diferentes (CPU híbrida) ===============================
// (1) Cada trabalhador fica preso a um núcleo lógico, na ordem: maior frequência
//     máxima primeiro, um fio por núcleo físico antes dos irmãos de SMT. Assim os
//     N primeiros trabalhadores são os N núcleos mais rápidos e o sistema não os
//     troca de lugar. WASMORCH_PAR_PIN=0 desliga.
// (2) A velocidade de cada trabalhador é medida no início (mesma conv em cada um,
//     sozinho) e as fatias (linhas ou canais) passam a ser proporcionais a ela.
//     WASMORCH_PAR_PESO=0 volta às fatias iguais.
// Só agendamento e tamanho de fatia: a conta continua toda nos kernels .wasm.
fn ler_num(p: &str) -> Option<u64> {
    std::fs::read_to_string(p).ok()?.trim().split(|c: char| c == ',' || c == '-').next()?.trim().parse().ok()
}
fn ordem_nucleos() -> Vec<usize> {
    let n = logicos();
    let mut v: Vec<(u64, bool, usize)> = (0..n)
        .map(|i| {
            let f = ler_num(&format!("/sys/devices/system/cpu/cpu{}/cpufreq/cpuinfo_max_freq", i)).unwrap_or(0);
            let prim = ler_num(&format!("/sys/devices/system/cpu/cpu{}/topology/thread_siblings_list", i)).map(|p| p as usize == i).unwrap_or(true);
            (f, prim, i)
        })
        .collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)).then(a.2.cmp(&b.2)));
    v.into_iter().map(|x| x.2).collect()
}
static ORDEM: OnceLock<Vec<usize>> = OnceLock::new();
fn pin_ligado() -> bool {
    std::env::var("WASMORCH_PAR_PIN").map(|v| v != "0").unwrap_or(true)
}
#[cfg(target_os = "linux")]
fn fixar_nucleo(id: usize) {
    extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    if !pin_ligado() {
        return;
    }
    let ordem = ORDEM.get_or_init(ordem_nucleos);
    let Some(&cpu) = ordem.get(id) else { return };
    let mut mask = [0u64; 16];
    if cpu >= 1024 {
        return;
    }
    mask[cpu / 64] |= 1u64 << (cpu % 64);
    let r = unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) };
    if r != 0 {
        eprintln!("[PAR] trabalhador {} não conseguiu se fixar no núcleo {}", id, cpu);
    }
}
#[cfg(not(target_os = "linux"))]
fn fixar_nucleo(_id: usize) {}

/// Velocidade relativa de cada trabalhador (1,0 = o mais rápido).
static PESOS: OnceLock<Vec<f64>> = OnceLock::new();
fn pesos() -> &'static Vec<f64> {
    PESOS.get_or_init(|| {
        let n = logicos();
        if std::env::var("WASMORCH_PAR_PESO").map(|v| v == "0").unwrap_or(false) {
            eprintln!("[PAR] fatias iguais (WASMORCH_PAR_PESO=0)");
            return vec![1.0; n];
        }
        match medir_velocidades() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[PAR] medição dos núcleos falhou ({:#}); fatias iguais", e);
                vec![1.0; n]
            }
        }
    })
}
fn medir_velocidades() -> Result<Vec<f64>> {
    let pool = pool();
    let (c, hw) = (64u32, 28u32);
    let k = (c * 9) as usize;
    let w: Arc<Vec<f32>> = Arc::new((0..(c as usize * k)).map(|i| ((i % 97) as f32 - 48.0) * 1e-3).collect());
    let x: Arc<Vec<f32>> = Arc::new((0..(c * hw * hw) as usize).map(|i| ((i % 89) as f32 - 44.0) * 1e-2).collect());
    let mut t = Vec::new();
    let t0 = std::time::Instant::now();
    for wi in 0..pool.tx.len() {
        let mut am = Vec::new();
        for rep in 0..5 {
            let (rtx, rrx) = mpsc::channel();
            let job = Job {
                kind: Kind::Conv, p: [c, c, hw, hw, 3, 3, 1, 1, 1], eps: 0.0, weights: Arc::clone(&w), w_rng: (0, c as usize * k),
                bias: Vec::new(), bn: [vec![], vec![], vec![], vec![]], input: Arc::clone(&x), in_off: 0, in_len: x.len(),
                out_len: (c * hw * hw) as usize, reply: rtx, idx: 0, wkey: Some("veloc#".to_string()), res: None, px: None, extra: None,
            };
            let ti = std::time::Instant::now();
            pool.tx[wi].lock().unwrap().send(job).map_err(|_| anyhow!("[PAR] trabalhador {} indisponível", wi))?;
            let (_, r, _, _) = rrx.recv().map_err(|_| anyhow!("[PAR] resposta perdida"))?;
            r?;
            if rep > 0 {
                am.push(ti.elapsed().as_secs_f64());
            }
        }
        am.sort_by(|a, b| a.partial_cmp(b).unwrap());
        t.push(am[am.len() / 2]);
    }
    let melhor = t.iter().cloned().fold(f64::INFINITY, f64::min);
    let v: Vec<f64> = t.iter().map(|x| melhor / x).collect();
    let ordem = ORDEM.get_or_init(ordem_nucleos);
    let txt: Vec<String> = v.iter().enumerate().map(|(i, x)| format!("{}{}:{:.2}", if pin_ligado() { "cpu" } else { "t" }, if pin_ligado() { ordem.get(i).copied().unwrap_or(i) } else { i }, x)).collect();
    eprintln!("[PAR] velocidade por trabalhador ({} ms): {}", t0.elapsed().as_millis(), txt.join(" "));
    Ok(v)
}
/// Reparte `total` unidades entre os `nw` primeiros trabalhadores, proporcional
/// à velocidade de cada um (cada um recebe pelo menos 1 se houver unidades).
fn cortes(total: usize, nw: usize) -> Vec<(usize, usize)> {
    let p = pesos();
    let ws: Vec<f64> = (0..nw).map(|i| p.get(i).copied().unwrap_or(1.0).max(0.05)).collect();
    let soma: f64 = ws.iter().sum();
    let mut out = Vec::with_capacity(nw);
    let mut acc = 0.0;
    let mut a = 0usize;
    for (i, w) in ws.iter().enumerate() {
        acc += w;
        let mut b = if i + 1 == nw { total } else { ((acc / soma) * total as f64).round() as usize };
        b = b.clamp(a.min(total), total);
        if b == a && a < total && total - a > nw - 1 - i {
            b = a + 1;
        }
        out.push((a, b));
        a = b;
    }
    out
}

fn kdir() -> String {
    std::env::var("WASMORCH_PAR_DIR").unwrap_or_else(|_| "../components/kernel".to_string())
}

/// Um trabalhador: carrega os 4 kernels uma vez e atende fatias.
fn worker_loop(id: usize, rx: mpsc::Receiver<Job>) -> Result<()> {
    let mut cfg = Config::default();
    cfg.wasm_component_model(true);
    let engine = Engine::new(&cfg)?;
    let mut linker: Linker<WState> = Linker::new(&engine);
    wasmtime_wasi::p2::add_to_linker_sync(&mut linker)?;
    let mut store = Store::new(&engine, WState { table: ResourceTable::new(), wasi: WasiCtxBuilder::new().inherit_stderr().build() });
    let d = kdir();
    let load = |p: &str| Component::from_file(&engine, format!("{}/{}", d, p)).map_err(|e| anyhow!("[PAR] kernel {}: {}", p, e));
    let c1 = w_conv::WConv::instantiate(&mut store, &load("conv/convworld_component.wasm")?, &linker)?;
    let c23 = w_convbn::WConvbn::instantiate(&mut store, &load("convbn/convbnworld_component.wasm")?, &linker)?;
    let c24 = w_convbnrelu::WConvbnrelu::instantiate(&mut store, &load("convbnrelu/convbnreluworld_component.wasm")?, &linker)?;
    let c25 = w_convbnsilu::WConvbnsilu::instantiate(&mut store, &load("convbnsilu/convbnsiluworld_component.wasm")?, &linker)?;
    let c27 = w_convbnsiluadd::WConvbnsiluadd::instantiate(&mut store, &load("convbnsiluadd/convbnsiluaddworld_component.wasm")?, &linker)?;
    let c8 = w_gemm::WGemm::instantiate(&mut store, &load("gemm/gemmworld_component.wasm")?, &linker)?;
    let c5 = w_add::WAdd::instantiate(&mut store, &load("add/addworld_component.wasm")?, &linker)?;
    let c26 = w_addrelu::WAddrelu::instantiate(&mut store, &load("addrelu/addreluworld_component.wasm")?, &linker)?;
    let c4 = w_maxpool::WMaxpool::instantiate(&mut store, &load("maxpool/maxpoolworld_component.wasm")?, &linker)?;
    let c10 = w_sigmoid::WSigmoid::instantiate(&mut store, &load("sigmoid/sigmoidworld_component.wasm")?, &linker)?;
    let c11 = w_mul::WMul::instantiate(&mut store, &load("mul/mulworld_component.wasm")?, &linker)?;
    let c14 = w_concat::WConcat::instantiate(&mut store, &load("concat/concatworld_component.wasm")?, &linker)?;
    let c16 = w_transpose::WTranspose::instantiate(&mut store, &load("transpose/transposeworld_component.wasm")?, &linker)?;
    let c18 = w_resize::WResize::instantiate(&mut store, &load("resize/resizeworld_component.wasm")?, &linker)?;
    if id == 0 {
        eprintln!("[PAR] trabalhadores prontos (kernels de {})", d);
    }
    let mut carregados: std::collections::HashSet<String> = std::collections::HashSet::new();
    while let Ok(j) = rx.recv() {
        let [co, ci, h, w, kh, kw, s, pd, g] = j.p;
        // 13/12 (v3): operação inteira num trabalhador
        if let Some(x) = j.extra {
            let tk0 = std::time::Instant::now();
            macro_rules! dd { ($m:ident, $w:ident) => { $m::exports::planner::$w::plan::Data { input: Vec::new(), output: Vec::new(), reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 } }; }
            let r: Result<Vec<f32>> = (|| -> Result<Vec<f32>> {
                Ok(match x {
                    Extra::Mul { a, b } => c11.planner_mulworld_plan().call_mul(&mut store, &a, &b, &dd!(w_mul, mulworld))?.output,
                    Extra::Concat { inputs, shapes, axis } => {
                        let ins: Vec<Vec<f32>> = inputs.iter().map(|v| (**v).clone()).collect();
                        c14.planner_concatworld_plan().call_concat(&mut store, &ins, &shapes, axis, &dd!(w_concat, concatworld))?.output
                    }
                    Extra::Transpose { x, shape, perm } => c16.planner_transposeworld_plan().call_transpose(&mut store, &x, &shape, &perm, &dd!(w_transpose, transposeworld))?.output,
                    Extra::Resize { x, c, h, w, sh, sw } => c18.planner_resizeworld_plan().call_resize(&mut store, &x, c, h, w, sh, sw, &dd!(w_resize, resizeworld))?.output,
                })
            })();
            let call_us = tk0.elapsed().as_micros() as u64;
            let _ = j.reply.send((j.idx, r, 0, call_us));
            continue;
        }
        // 13/12: soma / soma+ReLU (fatia de elementos), sigmoid e maxpool (fatia de canais)
        if matches!(j.kind, Kind::Add | Kind::AddRelu | Kind::MaxPool | Kind::Sigmoid) {
            let tc0 = std::time::Instant::now();
            let a = &j.input[j.in_off..j.in_off + j.in_len];
            let copy_us = tc0.elapsed().as_micros() as u64;
            let tk0 = std::time::Instant::now();
            let r: Result<Vec<f32>> = (|| -> Result<Vec<f32>> {
                Ok(match j.kind {
                    Kind::Add => {
                        let (bv, b0, b1) = j.res.as_ref().ok_or_else(|| anyhow!("[PAR] soma sem 2º operando"))?;
                        let d = w_add::exports::planner::addworld::plan::Data { input: Vec::new(), output: Vec::new(), reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 };
                        c5.planner_addworld_plan().call_add(&mut store, a, &bv[*b0..*b1], &d)?.output
                    }
                    Kind::AddRelu => {
                        let (bv, b0, b1) = j.res.as_ref().ok_or_else(|| anyhow!("[PAR] soma sem 2º operando"))?;
                        let d = w_addrelu::exports::planner::addreluworld::plan::Data { input: Vec::new(), output: Vec::new(), reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 };
                        c26.planner_addreluworld_plan().call_addrelu(&mut store, a, &bv[*b0..*b1], &d)?.output
                    }
                    Kind::Sigmoid => {
                        let d = w_sigmoid::exports::planner::sigmoidworld::plan::Data { input: a.to_vec(), output: vec![0.0f32; a.len()], reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 };
                        c10.planner_sigmoidworld_plan().call_sigmoid(&mut store, &d)?.output
                    }
                    _ => {
                        // p = [canais da fatia, -, h, w, kh, kw, stride, padding, -]
                        let d = w_maxpool::exports::planner::maxpoolworld::plan::Data { input: a.to_vec(), output: vec![0.0f32; j.out_len], reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 };
                        c4.planner_maxpoolworld_plan().call_maxpool(&mut store, co, h, w, kh, kw, s, pd, &d)?.output
                    }
                })
            })();
            let _ = (ci, g);
            let call_us = tk0.elapsed().as_micros() as u64;
            let _ = j.reply.send((j.idx, r, copy_us, call_us));
            continue;
        }
        if let Some(key) = j.wkey.as_deref() {
            let tc0 = std::time::Instant::now();
            let input = match &j.px { Some(x) => px_input(&j.input, x), None => j.input[j.in_off..j.in_off + j.in_len].to_vec() };
            let res_px: Option<Vec<f32>> = match (&j.px, &j.res) { (Some(x), Some((rv, _, _))) => Some(px_res(rv, co as usize, x)), _ => None };
            let copy_us = tc0.elapsed().as_micros() as u64;
            let tk0 = std::time::Instant::now();
            let wsl = &j.weights[j.w_rng.0..j.w_rng.1];
            let novo = !carregados.contains(key);
            let [sc, be, me, va] = &j.bn;
            macro_rules! img { ($m:ident, $w:ident) => { $m::exports::planner::$w::plan::Data { input, output: Vec::new(), reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 } }; }
            let r: Result<Vec<f32>> = (|| -> Result<Vec<f32>> {
                Ok(match j.kind {
                    Kind::Conv => {
                        let k = c1.planner_convworld_plan();
                        if novo { k.call_load_weights(&mut store, key, wsl, &j.bias)?; }
                        k.call_conv_w(&mut store, key, co, ci, h, w, kh, kw, s, pd, g, &img!(w_conv, convworld))?.output
                    }
                    Kind::ConvBn => {
                        let k = c23.planner_convbnworld_plan();
                        if novo { k.call_load_weights(&mut store, key, j.eps, wsl, &j.bias, sc, be, me, va)?; }
                        k.call_convbn_w(&mut store, key, co, ci, h, w, kh, kw, s, pd, g, &img!(w_convbn, convbnworld))?.output
                    }
                    Kind::ConvBnRelu => {
                        let k = c24.planner_convbnreluworld_plan();
                        if novo { k.call_load_weights(&mut store, key, j.eps, wsl, &j.bias, sc, be, me, va)?; }
                        k.call_convbnrelu_w(&mut store, key, co, ci, h, w, kh, kw, s, pd, g, &img!(w_convbnrelu, convbnreluworld))?.output
                    }
                    Kind::ConvBnSilu => {
                        let k = c25.planner_convbnsiluworld_plan();
                        if novo { k.call_load_weights(&mut store, key, j.eps, wsl, &j.bias, sc, be, me, va)?; }
                        k.call_convbnsilu_w(&mut store, key, co, ci, h, w, kh, kw, s, pd, g, &img!(w_convbnsilu, convbnsiluworld))?.output
                    }
                    Kind::ConvBnSiluAdd => {
                        let k = c27.planner_convbnsiluaddworld_plan();
                        if novo { k.call_load_weights(&mut store, key, j.eps, wsl, &j.bias, sc, be, me, va)?; }
                        let (rv, r0, r1) = j.res.as_ref().ok_or_else(|| anyhow!("[PAR] tipo 27 sem resíduo"))?;
                        let rs: &[f32] = match &res_px { Some(v) => v.as_slice(), None => &rv[*r0..*r1] };
                        k.call_convbnsiluadd_w(&mut store, key, co, ci, h, w, kh, kw, s, pd, g, &img!(w_convbnsiluadd, convbnsiluaddworld), rs)?.output
                    }
                    Kind::Gemm => {
                        // p = [out (fatia), in, ...]
                        let k = c8.planner_gemmworld_plan();
                        if novo { k.call_load_weights(&mut store, key, wsl, &j.bias)?; }
                        k.call_gemm_w(&mut store, key, ci, co, &img!(w_gemm, gemmworld))?.output
                    }
                    Kind::Add | Kind::AddRelu | Kind::MaxPool | Kind::Sigmoid | Kind::Single => unreachable!(),
                })
            })();
            if r.is_ok() && novo {
                carregados.insert(key.to_string());
            }
            let call_us = tk0.elapsed().as_micros() as u64;
            let _ = j.reply.send((j.idx, r, copy_us, call_us));
            continue;
        }
        let tc0 = std::time::Instant::now();
        let input = match &j.px { Some(x) => px_input(&j.input, x), None => j.input[j.in_off..j.in_off + j.in_len].to_vec() };
        let output = vec![0.0f32; j.out_len];
        let copy_us = tc0.elapsed().as_micros() as u64;
        let tk0 = std::time::Instant::now();
        let [sc, be, me, va] = j.bn;
        let r: Result<Vec<f32>> = (|| -> Result<Vec<f32>> {
            Ok(match j.kind {
                Kind::Conv => {
                    use w_conv::exports::planner::convworld::plan::Data;
                    let img = Data { input, output, reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 };
                    c1.planner_convworld_plan().call_conv(&mut store, co, ci, h, w, kh, kw, s, pd, g, &j.weights[j.w_rng.0..j.w_rng.1], &j.bias, &img)?.output
                }
                Kind::ConvBn => {
                    use w_convbn::exports::planner::convbnworld::plan::Data;
                    let img = Data { input, output, reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 };
                    c23.planner_convbnworld_plan().call_convbn(&mut store, co, ci, h, w, kh, kw, s, pd, g, j.eps, &j.weights[j.w_rng.0..j.w_rng.1], &j.bias, &sc, &be, &me, &va, &img)?.output
                }
                Kind::ConvBnRelu => {
                    use w_convbnrelu::exports::planner::convbnreluworld::plan::Data;
                    let img = Data { input, output, reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 };
                    c24.planner_convbnreluworld_plan().call_convbnrelu(&mut store, co, ci, h, w, kh, kw, s, pd, g, j.eps, &j.weights[j.w_rng.0..j.w_rng.1], &j.bias, &sc, &be, &me, &va, &img)?.output
                }
                Kind::ConvBnSilu => {
                    use w_convbnsilu::exports::planner::convbnsiluworld::plan::Data;
                    let img = Data { input, output, reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 };
                    c25.planner_convbnsiluworld_plan().call_convbnsilu(&mut store, co, ci, h, w, kh, kw, s, pd, g, j.eps, &j.weights[j.w_rng.0..j.w_rng.1], &j.bias, &sc, &be, &me, &va, &img)?.output
                }
                // o tipo 27 só existe com pesos guardados (weight-id)
                Kind::ConvBnSiluAdd => return Err(anyhow!("[PAR] tipo 27 sem weight-id")),
                Kind::Add | Kind::AddRelu | Kind::MaxPool | Kind::Sigmoid | Kind::Single => unreachable!(),
                Kind::Gemm => {
                    use w_gemm::exports::planner::gemmworld::plan::Data;
                    let img = Data { input, output, reply_to: String::new(), kernels: Vec::new(), current_kernel: 0, request: 0, from_step: 0, model_id: 0 };
                    c8.planner_gemmworld_plan().call_gemm(&mut store, ci, co, &j.weights[j.w_rng.0..j.w_rng.1], &j.bias, &img)?.output
                }
            })
        })();
        let call_us = tk0.elapsed().as_micros() as u64;
        let _ = j.reply.send((j.idx, r, copy_us, call_us));
    }
    Ok(())
}

fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        let n = logicos();
        eprintln!("[PAR] {} trabalhadores disponíveis (um por núcleo lógico; cópias isoladas do kernel)", n);
        let mut tx = Vec::new();
        for id in 0..n {
            let (t, r) = mpsc::channel::<Job>();
            std::thread::Builder::new()
                .name(format!("par-conv-{}", id))
                .spawn(move || {
                    fixar_nucleo(id);
                    if let Err(e) = worker_loop(id, r) {
                        eprintln!("[PAR] trabalhador {} parou: {:#}", id, e);
                    }
                })
                .expect("thread do trabalhador");
            tx.push(Mutex::new(t));
        }
        Pool { tx }
    })
}

/// Reparte uma camada, espera as fatias e concatena (ordem dos canais).
#[allow(clippy::too_many_arguments)]
fn run_layer(kind: Kind, p: [u32; 9], eps: f32, weights: Vec<f32>, bias: Vec<f32>, bn: [Vec<f32>; 4], input: Vec<f32>) -> Result<Vec<f32>> {
    run_layer_n(kind, p, eps, Arc::new(weights), bias, bn, Arc::new(input), par_n(), None, None)
}

#[allow(clippy::too_many_arguments)]
fn run_layer_n(kind: Kind, p: [u32; 9], eps: f32, weights: Arc<Vec<f32>>, bias: Vec<f32>, bn: [Vec<f32>; 4], input: Arc<Vec<f32>>, nmax: usize, wid: Option<&str>, res: Option<Arc<Vec<f32>>>) -> Result<Vec<f32>> {
    let pool = pool();
    // 13/12: medição interna (só com o arquivo prof_on na pasta do sys)
    let prof = std::path::Path::new("prof_on").exists();
    let t_ini = std::time::Instant::now();
    let [co, ci, h, w, kh, kw, s, pd, g0] = p;
    let g = g0.max(1);
    let oh = (h + 2 * pd - kh) / s + 1;
    let ow = (w + 2 * pd - kw) / s + 1;
    let npix = (oh * ow) as usize;
    let cout_pg = (co / g) as usize;
    let cin_pg = (ci / g) as usize;
    let k = cin_pg * (kh * kw) as usize;
    let macs = co as u64 * k as u64 * npix as u64;
    let hw = (h * w) as usize;
    // unidades de divisão: 4 canais (groups = 1) ou um grupo inteiro (groups > 1)
    let (unit, nunits) = if g == 1 { (4usize, (co as usize + 3) / 4) } else { (cout_pg, g as usize) };
    let nw = if macs < PAR_MIN_MACS { 1 } else { nmax.min(pool.tx.len()).min(nunits).max(1) };
    let (rtx, rrx) = mpsc::channel();
    // 13/12: por pixels quando a camada monta painel im2col (k>1, stride>1 ou
    // padding) e tem linhas de saída para todos; senão, por canais (como antes).
    // WASMORCH_PAR_SPLIT=canal força o modo antigo (comparação).
    let painel = !(kh == 1 && kw == 1 && s == 1 && pd == 0);
    if nw > 1 && g == 1 && painel && oh as usize >= 2 * nw && split_pixel() {
        return run_layer_px(kind, p, eps, weights, bias, bn, input, nw, wid, res, (rtx, rrx), prof, t_ini, oh as usize, ow as usize, k, macs);
    }
    let cs = cortes(nunits, nw);
    let mut parts = 0usize;
    for wi in 0..nw {
        let (u0, u1) = cs[wi];
        if u0 >= u1 {
            continue;
        }
        let c0 = (u0 * unit).min(co as usize);
        let c1 = (u1 * unit).min(co as usize);
        let sl = |v: &Vec<f32>| if v.is_empty() { Vec::new() } else { v[c0..c1].to_vec() };
        let (pc_in, pg, in_off, in_len) = if g == 1 {
            (ci, 1u32, 0usize, input.len())
        } else {
            ((u1 - u0) as u32 * cin_pg as u32, (u1 - u0) as u32, u0 * cin_pg * hw, (u1 - u0) * cin_pg * hw)
        };
        let job = Job {
            kind,
            p: [(c1 - c0) as u32, pc_in, h, w, kh, kw, s, pd, pg],
            eps,
            weights: Arc::clone(&weights),
            w_rng: (c0 * k, c1 * k),
            bias: sl(&bias),
            bn: [sl(&bn[0]), sl(&bn[1]), sl(&bn[2]), sl(&bn[3])],
            input: Arc::clone(&input),
            in_off,
            in_len,
            out_len: (c1 - c0) * npix,
            reply: rtx.clone(),
            idx: parts,
            wkey: wid.map(|w| format!("{}#{}-{}#{}", w, c0, c1, pg)),
            res: res.as_ref().map(|r| (Arc::clone(r), c0 * npix, c1 * npix)),
            px: None,
            extra: None,
        };
        pool.tx[wi].lock().unwrap().send(job).map_err(|_| anyhow!("[PAR] trabalhador {} indisponível", wi))?;
        parts += 1;
    }
    drop(rtx);
    let t_disp = t_ini.elapsed().as_micros() as u64;
    let mut wt: Vec<(u64, u64, u64)> = Vec::new(); // (cópia, chamada, chegada desde o início)
    let mut outs: Vec<Option<Vec<f32>>> = (0..parts).map(|_| None).collect();
    for _ in 0..parts {
        let (i, r, cu, ku) = rrx.recv().map_err(|_| anyhow!("[PAR] resposta perdida"))?;
        if prof {
            wt.push((cu, ku, t_ini.elapsed().as_micros() as u64));
        }
        outs[i] = Some(r?);
    }
    let t_wait = t_ini.elapsed().as_micros() as u64;
    let mut out = Vec::with_capacity(co as usize * npix);
    for o in outs.into_iter() {
        out.extend_from_slice(&o.unwrap());
    }
    if prof {
        prof_par(kind, p, npix, macs, parts, t_disp, t_wait, t_ini.elapsed().as_micros() as u64, &wt, "canal");
    }
    Ok(out)
}

/// 13/12: camada densa repartida por linhas de saída (blocos de 4).
fn run_gemm(c: &Camada, id: Option<&str>, in_f: u32, out_f: u32, input: Vec<f32>) -> Result<Vec<f32>> {
    let pool = pool();
    let prof = std::path::Path::new("prof_on").exists();
    let t_ini = std::time::Instant::now();
    let (nin, nout) = (in_f as usize, out_f as usize);
    let macs = (nin * nout) as u64;
    let nunits = nout.div_ceil(4);
    let nw = if macs < PAR_MIN_MACS { 1 } else { par_n().min(pool.tx.len()).min(nunits).max(1) };
    let per = nunits.div_ceil(nw);
    let input = Arc::new(input);
    let (rtx, rrx) = mpsc::channel();
    let mut parts = 0usize;
    for wi in 0..nw {
        let o0 = (wi * per * 4).min(nout);
        let o1 = ((wi + 1) * per * 4).min(nout);
        if o0 >= o1 {
            break;
        }
        let job = Job {
            kind: Kind::Gemm,
            p: [(o1 - o0) as u32, in_f, 0, 0, 0, 0, 0, 0, 1],
            eps: 0.0,
            weights: Arc::clone(&c.weights),
            w_rng: (o0 * nin, o1 * nin),
            bias: if c.bias.is_empty() { Vec::new() } else { c.bias[o0..o1].to_vec() },
            bn: [vec![], vec![], vec![], vec![]],
            input: Arc::clone(&input),
            in_off: 0,
            in_len: nin,
            out_len: o1 - o0,
            reply: rtx.clone(),
            idx: wi,
            wkey: id.map(|w| format!("{}#{}-{}", w, o0, o1)),
            res: None,
            px: None,
            extra: None,
        };
        pool.tx[wi].lock().unwrap().send(job).map_err(|_| anyhow!("[PAR] trabalhador {} indisponível", wi))?;
        parts += 1;
    }
    drop(rtx);
    let t_disp = t_ini.elapsed().as_micros() as u64;
    let mut wt = Vec::new();
    let mut outs: Vec<Option<Vec<f32>>> = (0..parts).map(|_| None).collect();
    for _ in 0..parts {
        let (i, r, cu, ku) = rrx.recv().map_err(|_| anyhow!("[PAR] resposta perdida"))?;
        if prof {
            wt.push((cu, ku, t_ini.elapsed().as_micros() as u64));
        }
        outs[i] = Some(r?);
    }
    let t_wait = t_ini.elapsed().as_micros() as u64;
    let mut out = Vec::with_capacity(nout);
    for o in outs.into_iter() {
        out.extend_from_slice(&o.unwrap());
    }
    if prof {
        prof_par(Kind::Gemm, [out_f, in_f, 1, 1, 1, 1, 1, 0, 1], 1, macs, parts, t_disp, t_wait, t_ini.elapsed().as_micros() as u64, &wt, "linhas");
    }
    Ok(out)
}

/// 13/12 (residentes v2): soma / soma+ReLU (fatias de elementos) e maxpool
/// (fatias de canais) nos trabalhadores, com o MESMO kernel .wasm do grupo.
fn run_elem(kind: Kind, a: Arc<Vec<f32>>, b: Option<Arc<Vec<f32>>>, mp: [u32; 6]) -> Result<Vec<f32>> {
    let pool = pool();
    // mp (maxpool) = [canais, h, w, kh, kw/stride/padding empacotados abaixo]
    let (units, in_u, out_u) = match kind {
        Kind::MaxPool => {
            let [ch, h, w, k, s, pd] = mp;
            let oh = ((h + 2 * pd - k) / s + 1) as usize;
            let ow = ((w + 2 * pd - k) / s + 1) as usize;
            (ch as usize, (h * w) as usize, oh * ow)
        }
        Kind::Sigmoid => (a.len(), 1, 1),
        _ => {
            let b = b.as_ref().ok_or_else(|| anyhow!("[PAR] soma sem 2º operando"))?;
            if b.len() != a.len() {
                return Err(anyhow!("[PAR] soma com tamanhos diferentes: {} e {}", a.len(), b.len()));
            }
            (a.len(), 1, 1)
        }
    };
    let total = units * in_u;
    let nw = if total < ELEM_MIN { 1 } else { par_n().min(pool.tx.len()).min(units).max(1) };
    // fatias de elementos alinhadas em 16 (vetores de 4 floats inteiros)
    let per = if kind == Kind::MaxPool { units.div_ceil(nw) } else { units.div_ceil(nw).div_ceil(16) * 16 };
    let (rtx, rrx) = mpsc::channel();
    let mut parts = 0usize;
    for wi in 0..nw {
        let u0 = (wi * per).min(units);
        let u1 = ((wi + 1) * per).min(units);
        if u0 >= u1 {
            break;
        }
        let p = match kind {
            Kind::MaxPool => [(u1 - u0) as u32, 0, mp[1], mp[2], mp[3], mp[3], mp[4], mp[5], 1],
            _ => [0; 9],
        };
        let job = Job {
            kind,
            p,
            eps: 0.0,
            weights: Arc::new(Vec::new()),
            w_rng: (0, 0),
            bias: Vec::new(),
            bn: [vec![], vec![], vec![], vec![]],
            input: Arc::clone(&a),
            in_off: u0 * in_u,
            in_len: (u1 - u0) * in_u,
            out_len: (u1 - u0) * out_u,
            reply: rtx.clone(),
            idx: wi,
            wkey: None,
            res: b.as_ref().map(|bv| (Arc::clone(bv), u0, u1)),
            px: None,
            extra: None,
        };
        pool.tx[wi].lock().unwrap().send(job).map_err(|_| anyhow!("[PAR] trabalhador {} indisponível", wi))?;
        parts += 1;
    }
    drop(rtx);
    let mut outs: Vec<Option<Vec<f32>>> = (0..parts).map(|_| None).collect();
    for _ in 0..parts {
        let (i, r, _, _) = rrx.recv().map_err(|_| anyhow!("[PAR] resposta perdida"))?;
        outs[i] = Some(r?);
    }
    if parts == 1 {
        return Ok(outs.pop().unwrap().unwrap());
    }
    let mut out = Vec::with_capacity(units * out_u);
    for o in outs.into_iter() {
        out.extend_from_slice(&o.unwrap());
    }
    Ok(out)
}

fn elem_saida(kind: Kind, a: Vec<f32>, b: Option<Vec<f32>>, mp: [u32; 6], request: u32) -> Vec<f32> {
    let out = run_elem(kind, resolve(a), b.map(resolve), mp).unwrap_or_else(|e| panic!("{:#}", e));
    if residente() { guarda_residente(request, out) } else { out }
}

impl bind::planner::addworld::plan::Host for ParHost {
    fn add(&mut self, a: Vec<f32>, b: Vec<f32>, rc: bind::planner::addworld::plan::Data) -> bind::planner::addworld::plan::Data {
        let bind::planner::addworld::plan::Data { input: _, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = rc;
        let out = elem_saida(Kind::Add, a, Some(b), [0; 6], request);
        bind::planner::addworld::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
    }
}
impl bind::planner::addreluworld::plan::Host for ParHost {
    fn addrelu(&mut self, a: Vec<f32>, b: Vec<f32>, rc: bind::planner::addreluworld::plan::Data) -> bind::planner::addreluworld::plan::Data {
        let bind::planner::addreluworld::plan::Data { input: _, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = rc;
        let out = elem_saida(Kind::AddRelu, a, Some(b), [0; 6], request);
        bind::planner::addreluworld::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
    }
}
impl bind::planner::maxpoolworld::plan::Host for ParHost {
    #[allow(clippy::too_many_arguments)]
    fn maxpool(&mut self, channels: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32,
               img: bind::planner::maxpoolworld::plan::Data) -> bind::planner::maxpoolworld::plan::Data {
        let bind::planner::maxpoolworld::plan::Data { input, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = img;
        if kh != kw {
            panic!("[PAR] maxpool com janela não quadrada ({}x{}) não suportado no caminho paralelo", kh, kw);
        }
        let out = elem_saida(Kind::MaxPool, input, None, [channels, h_in, w_in, kh, stride, padding], request);
        bind::planner::maxpoolworld::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
    }
}

static CONCAT_JUNTA: OnceLock<bool> = OnceLock::new();
fn concat_junta() -> bool {
    *CONCAT_JUNTA.get_or_init(|| std::env::var("WASMORCH_PAR_CONCAT").map(|v| v != "0").unwrap_or(true))
}

/// 13/12 (v3): roda uma operação inteira num trabalhador (rodízio entre os N).
fn run_single(x: Extra) -> Result<Vec<f32>> {
    static RR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let pool = pool();
    let wi = RR.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % par_n().min(pool.tx.len()).max(1);
    let (rtx, rrx) = mpsc::channel();
    let job = Job {
        kind: Kind::Single, p: [0; 9], eps: 0.0, weights: Arc::new(Vec::new()), w_rng: (0, 0), bias: Vec::new(),
        bn: [vec![], vec![], vec![], vec![]], input: Arc::new(Vec::new()), in_off: 0, in_len: 0, out_len: 0,
        reply: rtx, idx: 0, wkey: None, res: None, px: None, extra: Some(x),
    };
    pool.tx[wi].lock().unwrap().send(job).map_err(|_| anyhow!("[PAR] trabalhador {} indisponível", wi))?;
    let (_, r, _, _) = rrx.recv().map_err(|_| anyhow!("[PAR] resposta perdida"))?;
    r
}

fn single_saida(x: Extra, request: u32) -> Vec<f32> {
    let out = run_single(x).unwrap_or_else(|e| panic!("{:#}", e));
    if residente() { guarda_residente(request, out) } else { out }
}

macro_rules! dados {
    ($m:ident, $out:expr, $rc:ident) => {{
        let bind::planner::$m::plan::Data { input: _, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = $rc;
        let out = $out(request);
        bind::planner::$m::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
    }};
}

impl bind::planner::sigmoidworld::plan::Host for ParHost {
    fn sigmoid(&mut self, img: bind::planner::sigmoidworld::plan::Data) -> bind::planner::sigmoidworld::plan::Data {
        let input = img.input.clone();
        dados!(sigmoidworld, |rq| elem_saida(Kind::Sigmoid, input, None, [0; 6], rq), img)
    }
}
impl bind::planner::mulworld::plan::Host for ParHost {
    fn mul(&mut self, a: Vec<f32>, b: Vec<f32>, rc: bind::planner::mulworld::plan::Data) -> bind::planner::mulworld::plan::Data {
        dados!(mulworld, |rq| single_saida(Extra::Mul { a: resolve(a), b: resolve(b) }, rq), rc)
    }
}
impl bind::planner::concatworld::plan::Host for ParHost {
    fn concat(&mut self, inputs: Vec<Vec<f32>>, shapes: Vec<Vec<u32>>, axis: u32, rc: bind::planner::concatworld::plan::Data) -> bind::planner::concatworld::plan::Data {
        let inputs: Vec<Arc<Vec<f32>>> = inputs.into_iter().map(resolve).collect();
        // 13/12c: com o produto das dimensões antes do eixo = 1 (o caso do YOLO,
        // lote 1, eixo dos canais), concatenar é só pôr os tensores em sequência:
        // a mesma junção que o runtime já faz com as fatias dos trabalhadores. Sem
        // kernel e sem atravessar memória de componente. WASMORCH_PAR_CONCAT=0 desliga.
        let fora = shapes.iter().all(|sh| sh.iter().take(axis as usize).map(|&d| d.max(1) as u64).product::<u64>() == 1);
        if fora && concat_junta() {
            return dados!(concatworld, |rq| {
                let total: usize = inputs.iter().map(|v| v.len()).sum();
                let mut out = Vec::with_capacity(total);
                for v in inputs.iter() {
                    out.extend_from_slice(v);
                }
                if residente() { guarda_residente(rq, out) } else { out }
            }, rc);
        }
        dados!(concatworld, |rq| single_saida(Extra::Concat { inputs, shapes, axis }, rq), rc)
    }
}
impl bind::planner::transposeworld::plan::Host for ParHost {
    fn transpose(&mut self, input: Vec<f32>, shape: Vec<u32>, perm: Vec<u32>, rc: bind::planner::transposeworld::plan::Data) -> bind::planner::transposeworld::plan::Data {
        dados!(transposeworld, |rq| single_saida(Extra::Transpose { x: resolve(input), shape, perm }, rq), rc)
    }
}
impl bind::planner::resizeworld::plan::Host for ParHost {
    #[allow(clippy::too_many_arguments)]
    fn resize(&mut self, input: Vec<f32>, channels: u32, h_in: u32, w_in: u32, scale_h: f32, scale_w: f32, rc: bind::planner::resizeworld::plan::Data) -> bind::planner::resizeworld::plan::Data {
        dados!(resizeworld, |rq| single_saida(Extra::Resize { x: resolve(input), c: channels, h: h_in, w: w_in, sh: scale_h, sw: scale_w }, rq), rc)
    }
}
/// Reshape não faz conta: o apelido passa adiante como está (sem cópia nem trabalhador).
impl bind::planner::reshapeworld::plan::Host for ParHost {
    fn reshape(&mut self, input: Vec<f32>, rc: bind::planner::reshapeworld::plan::Data) -> bind::planner::reshapeworld::plan::Data {
        dados!(reshapeworld, |_rq| input, rc)
    }
}

impl bind::planner::gemmworld::plan::Host for ParHost {
    fn load_weights(&mut self, weight_id: String, weights: Vec<f32>, bias: Vec<f32>) {
        guardar(Kind::Gemm, weight_id, Camada { eps: 0.0, weights: Arc::new(weights), bias, bn: [vec![], vec![], vec![], vec![]] });
    }
    fn gemm_w(&mut self, weight_id: String, in_features: u32, out_features: u32,
              img: bind::planner::gemmworld::plan::Data) -> bind::planner::gemmworld::plan::Data {
        let bind::planner::gemmworld::plan::Data { input, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = img;
        let id = format!("{:?}:{}", Kind::Gemm, weight_id);
        let c = camadas().lock().unwrap().get(id.as_str()).cloned().unwrap_or_else(|| panic!("[PAR] weight-id sem load-weights: {}", id));
        let out = run_gemm(&c, Some(&id), in_features, out_features, (*resolve(input)).clone()).unwrap_or_else(|e| panic!("{:#}", e));
        bind::planner::gemmworld::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
    }
    fn gemm(&mut self, in_features: u32, out_features: u32, weights: Vec<f32>, bias: Vec<f32>,
            result_container: bind::planner::gemmworld::plan::Data) -> bind::planner::gemmworld::plan::Data {
        let bind::planner::gemmworld::plan::Data { input, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = result_container;
        let c = Camada { eps: 0.0, weights: Arc::new(weights), bias, bn: [vec![], vec![], vec![], vec![]] };
        let out = run_gemm(&c, None, in_features, out_features, input).unwrap_or_else(|e| panic!("{:#}", e));
        bind::planner::gemmworld::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
    }
}

static SPLIT_PIXEL: OnceLock<bool> = OnceLock::new();
fn split_pixel() -> bool {
    *SPLIT_PIXEL.get_or_init(|| {
        let v = std::env::var("WASMORCH_PAR_SPLIT").unwrap_or_default();
        let px = v != "canal";
        eprintln!("[PAR] divisão das camadas com painel: {}", if px { "por pixels (linhas de saída)" } else { "por canais (WASMORCH_PAR_SPLIT=canal)" });
        px
    })
}

type Canal = (mpsc::Sender<(usize, Result<Vec<f32>>, u64, u64)>, mpsc::Receiver<(usize, Result<Vec<f32>>, u64, u64)>);

/// 13/12: camada repartida por faixas de linhas de saída (pesos inteiros em
/// cada trabalhador, guardados uma vez; entrada só da faixa + borda).
#[allow(clippy::too_many_arguments)]
fn run_layer_px(kind: Kind, p: [u32; 9], eps: f32, weights: Arc<Vec<f32>>, bias: Vec<f32>, bn: [Vec<f32>; 4], input: Arc<Vec<f32>>, nw: usize,
                wid: Option<&str>, res: Option<Arc<Vec<f32>>>, (rtx, rrx): Canal, prof: bool, t_ini: std::time::Instant,
                oh: usize, ow: usize, k: usize, macs: u64) -> Result<Vec<f32>> {
    let pool = pool();
    let [co, ci, h, w, kh, kw, s, pd, _] = p;
    let (co_u, s_u, pd_u, kh_u) = (co as usize, s as usize, pd as usize, kh as usize);
    let cs = cortes(oh, nw);
    let mut faixas = Vec::new();
    for wi in 0..nw {
        let (r0, r1) = cs[wi];
        if r0 >= r1 {
            continue;
        }
        let nr = r1 - r0;
        let x = Px { ci: ci as usize, h: h as usize, w: w as usize, pad: pd_u, iy0: (r0 * s_u) as i64 - pd_u as i64,
                     rows: (nr - 1) * s_u + kh_u, r0, nr, oh, ow };
        let job = Job {
            kind,
            p: [co, ci, x.rows as u32, w + 2 * pd, kh, kw, s, 0, 1],
            eps,
            weights: Arc::clone(&weights),
            w_rng: (0, co_u * k),
            bias: bias.clone(),
            bn: bn.clone(),
            input: Arc::clone(&input),
            in_off: 0,
            in_len: 0,
            out_len: co_u * nr * ow,
            reply: rtx.clone(),
            idx: faixas.len(),
            wkey: wid.map(|w| format!("{}#px", w)),
            res: res.as_ref().map(|r| (Arc::clone(r), 0, 0)),
            px: Some(x),
            extra: None,
        };
        pool.tx[wi].lock().unwrap().send(job).map_err(|_| anyhow!("[PAR] trabalhador {} indisponível", wi))?;
        faixas.push((r0, nr));
    }
    drop(rtx);
    let parts = faixas.len();
    let t_disp = t_ini.elapsed().as_micros() as u64;
    let mut wt: Vec<(u64, u64, u64)> = Vec::new();
    let mut outs: Vec<Option<Vec<f32>>> = (0..parts).map(|_| None).collect();
    for _ in 0..parts {
        let (i, r, cu, ku) = rrx.recv().map_err(|_| anyhow!("[PAR] resposta perdida"))?;
        if prof {
            wt.push((cu, ku, t_ini.elapsed().as_micros() as u64));
        }
        outs[i] = Some(r?);
    }
    let t_wait = t_ini.elapsed().as_micros() as u64;
    // junta: saída [co][oh][ow]; cada faixa é [co][nr][ow]
    let mut out = vec![0.0f32; co_u * oh * ow];
    for (i, o) in outs.into_iter().enumerate() {
        let o = o.unwrap();
        let (r0, nr) = faixas[i];
        if o.len() != co_u * nr * ow {
            return Err(anyhow!("[PAR] faixa {} com {} floats (esperado {})", i, o.len(), co_u * nr * ow));
        }
        for c in 0..co_u {
            let d = c * oh * ow + r0 * ow;
            out[d..d + nr * ow].copy_from_slice(&o[c * nr * ow..(c + 1) * nr * ow]);
        }
    }
    if prof {
        prof_par(kind, p, oh * ow, macs, parts, t_disp, t_wait, t_ini.elapsed().as_micros() as u64, &wt, "pixel");
    }
    Ok(out)
}

/// 13/12: uma linha por camada em prof_par.csv (pasta do sys):
/// tempos do lado do grupo (repartir, esperar, juntar) e de cada trabalhador
/// (cópia da entrada, chamada do kernel; máximo, mínimo e soma).
#[allow(clippy::too_many_arguments)]
fn prof_par(kind: Kind, p: [u32; 9], npix: usize, macs: u64, parts: usize, t_disp: u64, t_wait: u64, t_end: u64, wt: &[(u64, u64, u64)], modo: &str) {
    use std::io::Write;
    let novo = !std::path::Path::new("prof_par.csv").exists();
    let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("prof_par.csv") else { return };
    if novo {
        let _ = writeln!(f, "t_us,kind,c_out,c_in,h,w,k,stride,groups,npix,macs,parts,disp_us,wait_us,concat_us,total_us,copy_max,copy_sum,call_max,call_min,call_sum,first_arrival,last_arrival,modo");
    }
    let cmax = wt.iter().map(|x| x.0).max().unwrap_or(0);
    let csum: u64 = wt.iter().map(|x| x.0).sum();
    let kmax = wt.iter().map(|x| x.1).max().unwrap_or(0);
    let kmin = wt.iter().map(|x| x.1).min().unwrap_or(0);
    let ksum: u64 = wt.iter().map(|x| x.1).sum();
    let a0 = wt.iter().map(|x| x.2).min().unwrap_or(0);
    let a1 = wt.iter().map(|x| x.2).max().unwrap_or(0);
    let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_micros()).unwrap_or(0);
    let _ = writeln!(f, "{},{:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        ts, kind, p[0], p[1], p[2], p[3], p[4], p[6], p[8], npix, macs, parts, t_disp, t_wait - t_disp, t_end - t_wait, t_end, cmax, csum, kmax, kmin, ksum, a0, a1, modo);
}

// ---- pesos guardados por weight-id (10/12) ----------------------------------
struct Camada {
    eps: f32,
    weights: Arc<Vec<f32>>,
    bias: Vec<f32>,
    bn: [Vec<f32>; 4],
}
static CAMADAS: OnceLock<Mutex<std::collections::HashMap<String, Arc<Camada>>>> = OnceLock::new();
fn camadas() -> &'static Mutex<std::collections::HashMap<String, Arc<Camada>>> {
    CAMADAS.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}
// chave = tipo + weight-id (o mesmo arquivo de pesos pode aparecer em tipos
// diferentes de kernel, ex. conv num DFG e convbn noutro)
fn guardar(kind: Kind, id: String, c: Camada) {
    camadas().lock().unwrap().insert(format!("{:?}:{}", kind, id), Arc::new(c));
}
fn rodar_w(kind: Kind, id: &str, p: [u32; 9], input: Vec<f32>, res: Option<Vec<f32>>, request: u32) -> Vec<f32> {
    // 13/12: pedido do grupo para transformar um apelido em dado
    if id == "#fetch" {
        return (*resolve(input)).clone();
    }
    let id = &format!("{:?}:{}", kind, id);
    let c = camadas().lock().unwrap().get(id.as_str()).cloned().unwrap_or_else(|| panic!("[PAR] weight-id sem load-weights: {}", id));
    let out = run_layer_n(kind, p, c.eps, Arc::clone(&c.weights), c.bias.clone(), c.bn.clone(), resolve(input), par_n(), Some(id), res.map(resolve))
        .unwrap_or_else(|e| panic!("{:#}", e));
    if residente() { guarda_residente(request, out) } else { out }
}

// ===== 13/12: tensores residentes =============================================
// A saída de uma conv paralela fica no runtime e o grupo recebe só um apelido de
// 3 floats [MARCA, id, 7777]. A conv paralela seguinte recebe o apelido e usa o
// tensor direto (sem atravessar a fronteira do componente duas vezes); qualquer
// outro uso pede o dado ("#fetch"). Guarda as saídas das 4 últimas requisições.
// WASMORCH_PAR_RESIDENT=0 desliga (comparação).
const RES_MARCA: f32 = -1.2345678e38;
const RES_FIM: f32 = 7777.0;
struct Residentes { mapa: HashMap<u32, (u32, Arc<Vec<f32>>)>, prox: u32, recentes: std::collections::VecDeque<u32> }
static RESID: OnceLock<Mutex<Residentes>> = OnceLock::new();
fn resid() -> &'static Mutex<Residentes> {
    RESID.get_or_init(|| Mutex::new(Residentes { mapa: HashMap::new(), prox: 1, recentes: std::collections::VecDeque::new() }))
}
static RESIDENTE: OnceLock<bool> = OnceLock::new();
fn residente() -> bool {
    *RESIDENTE.get_or_init(|| {
        let on = std::env::var("WASMORCH_PAR_RESIDENT").map(|v| v != "0").unwrap_or(true);
        eprintln!("[PAR] tensores residentes: {}", if on { "ligados" } else { "desligados (WASMORCH_PAR_RESIDENT=0)" });
        on
    })
}
fn e_apelido(v: &[f32]) -> bool {
    v.len() == 3 && v[0] == RES_MARCA && v[2] == RES_FIM
}
fn resolve(v: Vec<f32>) -> Arc<Vec<f32>> {
    if !e_apelido(&v) {
        return Arc::new(v);
    }
    let id = v[1] as u32;
    let g = resid().lock().unwrap();
    Arc::clone(&g.mapa.get(&id).unwrap_or_else(|| panic!("[PAR] tensor residente {} não encontrado (já descartado?)", id)).1)
}
fn guarda_residente(request: u32, out: Vec<f32>) -> Vec<f32> {
    let mut g = resid().lock().unwrap();
    if !g.recentes.contains(&request) {
        g.recentes.push_back(request);
        while g.recentes.len() > 4 {
            let velho = g.recentes.pop_front().unwrap();
            g.mapa.retain(|_, (r, _)| *r != velho);
        }
    }
    let id = g.prox;
    g.prox = if g.prox >= 16_000_000 { 1 } else { g.prox + 1 };
    g.mapa.insert(id, (request, Arc::new(out)));
    vec![RES_MARCA, id as f32, RES_FIM]
}

// ---- lado do grupo: implementação das 4 interfaces importadas ----------------
pub struct ParHost;
pub struct ParHostD;
impl HasData for ParHostD {
    type Data<'a> = ParHost;
}

macro_rules! host_bn {
    ($m:ident, $fn:ident, $fnw:ident, $kind:expr) => {
        impl bind::planner::$m::plan::Host for ParHost {
            #[allow(clippy::too_many_arguments)]
            fn load_weights(&mut self, weight_id: String, epsilon: f32, weights: Vec<f32>, bias: Vec<f32>,
                            scale: Vec<f32>, beta: Vec<f32>, mean: Vec<f32>, var: Vec<f32>) {
                guardar($kind, weight_id, Camada { eps: epsilon, weights: Arc::new(weights), bias, bn: [scale, beta, mean, var] });
            }
            #[allow(clippy::too_many_arguments)]
            fn $fnw(&mut self, weight_id: String, c_out: u32, c_in: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32, groups: u32,
                    img: bind::planner::$m::plan::Data) -> bind::planner::$m::plan::Data {
                let bind::planner::$m::plan::Data { input, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = img;
                let out = rodar_w($kind, &weight_id, [c_out, c_in, h_in, w_in, kh, kw, stride, padding, groups], input, None, request);
                bind::planner::$m::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
            }
            #[allow(clippy::too_many_arguments)]
            fn $fn(&mut self, c_out: u32, c_in: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32, groups: u32, epsilon: f32,
                   weights: Vec<f32>, bias: Vec<f32>, scale: Vec<f32>, beta: Vec<f32>, mean: Vec<f32>, var: Vec<f32>,
                   img: bind::planner::$m::plan::Data) -> bind::planner::$m::plan::Data {
                // 09/12: a entrada NÃO volta ao grupo (o grupo só usa a saída; antes
                // o kernel devolvia a entrada inteira, mais uma cópia por camada)
                let bind::planner::$m::plan::Data { input, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = img;
                let out = run_layer($kind, [c_out, c_in, h_in, w_in, kh, kw, stride, padding, groups], epsilon, weights, bias, [scale, beta, mean, var], input)
                    .unwrap_or_else(|e| panic!("{:#}", e));
                bind::planner::$m::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
            }
        }
    };
}
host_bn!(convbnworld, convbn, convbn_w, Kind::ConvBn);
host_bn!(convbnreluworld, convbnrelu, convbnrelu_w, Kind::ConvBnRelu);
host_bn!(convbnsiluworld, convbnsilu, convbnsilu_w, Kind::ConvBnSilu);

impl bind::planner::convworld::plan::Host for ParHost {
    fn load_weights(&mut self, weight_id: String, weights: Vec<f32>, bias: Vec<f32>) {
        guardar(Kind::Conv, weight_id, Camada { eps: 0.0, weights: Arc::new(weights), bias, bn: [vec![], vec![], vec![], vec![]] });
    }
    #[allow(clippy::too_many_arguments)]
    fn conv_w(&mut self, weight_id: String, c_out: u32, c_in: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32, groups: u32,
              img: bind::planner::convworld::plan::Data) -> bind::planner::convworld::plan::Data {
        let bind::planner::convworld::plan::Data { input, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = img;
        let out = rodar_w(Kind::Conv, &weight_id, [c_out, c_in, h_in, w_in, kh, kw, stride, padding, groups], input, None, request);
        bind::planner::convworld::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
    }
    fn conv(&mut self, c_out: u32, c_in: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32, groups: u32,
            weights: Vec<f32>, bias: Vec<f32>, img: bind::planner::convworld::plan::Data) -> bind::planner::convworld::plan::Data {
        let bind::planner::convworld::plan::Data { input, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = img;
        let e = Vec::new;
        let out = run_layer(Kind::Conv, [c_out, c_in, h_in, w_in, kh, kw, stride, padding, groups], 0.0, weights, bias, [e(), e(), e(), e()], input)
            .unwrap_or_else(|e| panic!("{:#}", e));
        bind::planner::convworld::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
    }
}

// 13/12: tipo 27 (só a versão com pesos guardados)
impl bind::planner::convbnsiluaddworld::plan::Host for ParHost {
    #[allow(clippy::too_many_arguments)]
    fn load_weights(&mut self, weight_id: String, epsilon: f32, weights: Vec<f32>, bias: Vec<f32>,
                    scale: Vec<f32>, beta: Vec<f32>, mean: Vec<f32>, var: Vec<f32>) {
        guardar(Kind::ConvBnSiluAdd, weight_id, Camada { eps: epsilon, weights: Arc::new(weights), bias, bn: [scale, beta, mean, var] });
    }
    #[allow(clippy::too_many_arguments)]
    fn convbnsiluadd_w(&mut self, weight_id: String, c_out: u32, c_in: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32, groups: u32,
                       img: bind::planner::convbnsiluaddworld::plan::Data, res: Vec<f32>) -> bind::planner::convbnsiluaddworld::plan::Data {
        let bind::planner::convbnsiluaddworld::plan::Data { input, output: _, reply_to, kernels, current_kernel, request, from_step, model_id } = img;
        let out = rodar_w(Kind::ConvBnSiluAdd, &weight_id, [c_out, c_in, h_in, w_in, kh, kw, stride, padding, groups], input, Some(res), request);
        bind::planner::convbnsiluaddworld::plan::Data { input: Vec::new(), output: out, reply_to, kernels, current_kernel, request, from_step, model_id }
    }
}

/// Registra as 4 interfaces no linker do grupo e sobe os trabalhadores.
pub fn add_to_linker<T: 'static>(linker: &mut Linker<T>) -> Result<()> {
    bind::planner::convworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::convbnworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::convbnreluworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::convbnsiluworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::convbnsiluaddworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::gemmworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::addworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::addreluworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::maxpoolworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::sigmoidworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::mulworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::concatworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::reshapeworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::transposeworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    bind::planner::resizeworld::plan::add_to_linker::<T, ParHostD>(linker, |_| ParHost)?;
    let _ = pool();
    let n = par_n();
    eprintln!("[PAR] conv de CPU em {} trabalhadores por camada", n);
    Ok(())
}
