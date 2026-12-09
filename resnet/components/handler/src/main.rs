/*
TODO LIST
1 - Definição de como ele receberá a informação de qual é o primeiro kernel. na pratica, queroq ue ele receba demanda, comunique o orquestrador, o orquestrador vai processar e enfim, fazer o trabalho dele e vai enviar só qual é o ip do primeiro kernel. Por hora, estou usando manual: manual_kernel_address
2 - 


*/


use serde::Deserialize;
use std::io::{BufRead, BufReader, Write, Read};
use std::net::{TcpStream, TcpListener};
use std::collections::HashMap;
use std::fs::File;
use std::time::Instant;
use std::env;


// 08/12: sem msgpack. Requisição do client = WOR2, quadro para o grupo = WOF2
// (formatos em handle_client). O handler não converte a imagem: os bytes vão
// direto do socket para dentro do quadro que segue para o grupo.
const REQ_MAGIC: &[u8; 4] = b"WOR2";
const REQ_HDR: usize = 14; // "WOR2" | request_id u32 | model_id u32 | reply_port u16
const WIRE_MAGIC: &[u8; 4] = b"WOF2";
const WIRE_HDR: usize = 24;

#[derive(Deserialize, Debug)]
struct RoutingTable {
    table: HashMap<u8, String>,
    node_scores: HashMap<u8, f32>,
    assignments: HashMap<u8, Vec<u8>>,
    // 09/11: corte por camada (ver build_custom.py). Se o 1º passo do modelo
    // cai numa faixa, a requisição vai direto pro nó daquela faixa.
    #[serde(default)]
    step_routes: HashMap<String, Vec<StepRange>>,
    // 12/11: versão do corte por modelo e histórico das versões (cut_ctl.py).
    #[serde(default)]
    route_version: HashMap<String, u32>,
    #[serde(default)]
    step_routes_hist: HashMap<String, HashMap<String, Vec<StepRange>>>,
}

#[derive(Deserialize, Debug)]
struct StepRange {
    de: u32,
    ate: u32,
    no: String,
}

#[derive(Deserialize, Debug)]
struct StepNode {
    step: u32,
    kernel_type: u8,
    #[serde(default)]
    next_steps: Vec<u32>,
}

#[derive(Deserialize, Debug)]
struct ModelGraph {
    model: String,
    steps: Vec<StepNode>,
}

/// Entrada do registro central de modelos (resnet/models.json, gerado e
/// mantido pelo onnx_to_dfg.py — ver claude/project-state.md). `kernels`
/// não é usado aqui (é consumido pelo orquestrador como demanda real),
/// mas faz parte do schema do arquivo.
#[derive(Deserialize, Debug, Clone)]
struct ModelEntry {
    name: String,
    dfg_path: String,
    #[allow(dead_code)]
    kernels: Vec<u8>,
}

type ModelsRegistry = HashMap<String, ModelEntry>;

/// Caminho do registro central, relativo ao cwd do handler
/// (resnet/components/handler/) — dois níveis acima, em resnet/models.json.
/// #### TODO: ajustar se a árvore de pastas mudar.
const MODELS_JSON_PATH: &str = "../../models.json";

// 04/11 (otimização A3): prints por requisição desligados. Para depurar,
// troque VERBOSE para true. Erros continuam sempre ligados (eprintln!).
const VERBOSE: bool = false;
macro_rules! vprintln {
    ($($t:tt)*) => { if VERBOSE { println!($($t)*); } };
}

/// 04/11 (otimização A1): lê o JSON inteiro de uma vez. serde_json::from_reader
/// sobre File sem buffer faz uma leitura por byte: o grafo do modelo (26–100 KB)
/// custava ~20 ms por requisição só para ser lido.
fn read_json_file<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> Result<T, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

// 08/12: cache dos JSON (models.json, grafos, routing_table). Relê só quando a
// data de modificação ou o tamanho do arquivo mudam (o sys e o roam_ctl
// reescrevem a routing_table nos cortes). Custo por requisição: um stat por arquivo.
type JsonCache<T> = std::cell::RefCell<HashMap<std::path::PathBuf, (std::time::SystemTime, u64, std::rc::Rc<T>)>>;

thread_local! {
    static C_MODELS: JsonCache<ModelsRegistry> = std::cell::RefCell::new(HashMap::new());
    static C_GRAPHS: JsonCache<ModelGraph> = std::cell::RefCell::new(HashMap::new());
    static C_ROUTING: JsonCache<RoutingTable> = std::cell::RefCell::new(HashMap::new());
}

fn cached_json<T: serde::de::DeserializeOwned>(
    cache: &'static std::thread::LocalKey<JsonCache<T>>,
    path: &std::path::Path,
) -> Result<std::rc::Rc<T>, String> {
    let md = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let mt = md.modified().map_err(|e| e.to_string())?;
    let len = md.len();
    if let Some(v) = cache.with(|c| c.borrow().get(path).filter(|(m, l, _)| *m == mt && *l == len).map(|(_, _, v)| v.clone())) {
        return Ok(v);
    }
    let v = std::rc::Rc::new(read_json_file::<T>(path)?);
    cache.with(|c| c.borrow_mut().insert(path.to_path_buf(), (mt, len, v.clone())));
    Ok(v)
}

// ===== 07/12: gravação em segundo plano (perfil e rastreio) =====
// As linhas vão por um canal para uma thread que grava com buffer e esvazia o
// buffer quando a fila fica 200 ms parada. A requisição só paga o envio no canal.
mod bg {
    use std::io::Write;
    use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
    use std::sync::Mutex;
    use std::time::Duration;

    pub struct Writer(Mutex<Sender<String>>);

    impl Writer {
        pub fn new(path: &str, header: &str) -> Writer {
            let (tx, rx) = channel::<String>();
            let path = path.to_string();
            let header = header.to_string();
            std::thread::spawn(move || {
                let new = std::fs::metadata(&path).map(|m| m.len() == 0).unwrap_or(true);
                let f = match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("[PROF] não abriu {}: {}", path, e);
                        return;
                    }
                };
                let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
                if new && !header.is_empty() {
                    let _ = writeln!(w, "{}", header);
                }
                loop {
                    match rx.recv_timeout(Duration::from_millis(200)) {
                        Ok(l) => {
                            let _ = w.write_all(l.as_bytes());
                            let _ = w.write_all(b"\n");
                        }
                        Err(RecvTimeoutError::Timeout) => {
                            let _ = w.flush();
                        }
                        Err(RecvTimeoutError::Disconnected) => {
                            let _ = w.flush();
                            break;
                        }
                    }
                }
            });
            Writer(Mutex::new(tx))
        }

        pub fn line(&self, l: String) {
            if let Ok(t) = self.0.lock() {
                let _ = t.send(l);
            }
        }
    }
}

static PROF_W: std::sync::OnceLock<bg::Writer> = std::sync::OnceLock::new();
static TRACE_W: std::sync::OnceLock<bg::Writer> = std::sync::OnceLock::new();
const PROF_FLAG: &str = "../../sys_test/prof_on";

fn now_us() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_micros() as u64).unwrap_or(0)
}

//fn main() -> std::io::Result<()> {
fn handle_client(mut stream: TcpStream) -> std::io::Result<()> {
    let start_total = Instant::now(); // Time counter 1 measures 
    let prof = std::path::Path::new(PROF_FLAG).exists(); // 07/12
    let p_accept = now_us();

    // 1. RECEBER O CABEÇALHO COM O TAMANHO DO PACOTE DO CLIENTE
    let mut len_buf = [0u8; 4];
    if let Err(e) = stream.read_exact(&mut len_buf) {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            return Ok(()); // Cliente desconectou normalmente
        }
        return Err(e);
    }

    let payload_len = u32::from_be_bytes(len_buf) as usize;
    let p_in_bytes = payload_len as u64 + 4;
    vprintln!("Recebendo requisição do cliente ({} bytes)...", payload_len);

    // 2. CABEÇALHO WOR2 (08/12; antes ClientRequest em msgpack)
    //   "WOR2" | request_id u32 | model_id u32 | reply_port u16 | imagem (f32 LE)
    if payload_len < REQ_HDR {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "requisição curta demais"));
    }
    let mut rh = [0u8; REQ_HDR];
    stream.read_exact(&mut rh)?;
    let p_hdr = now_us();
    if &rh[0..4] != REQ_MAGIC {
        eprintln!("[ERRO] requisição sem o cabeçalho WOR2 (client antigo?) — descartada.");
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "sem WOR2"));
    }
    let request_id = u32::from_le_bytes([rh[4], rh[5], rh[6], rh[7]]);
    let req_model_id = u32::from_le_bytes([rh[8], rh[9], rh[10], rh[11]]);
    let req_reply_port = u16::from_le_bytes([rh[12], rh[13]]);
    let img_len = payload_len - REQ_HDR;
    if img_len % 4 != 0 {
        eprintln!("Erro: Tamanho de bytes da imagem incompatível com float32.");
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Corrupted binary payload"));
    }

    // 3. QUADRO WOF2 MONTADO NO LUGAR: a imagem é lida do socket direto para a
    // posição final dentro do quadro (sem converter para float, sem copiar).
    let client_ip_only = stream.peer_addr()?.ip();
    let reply_port = if req_reply_port == 0 { 9000 } else { req_reply_port };
    let reply_to = format!("{}:{}", client_ip_only, reply_port);
    let rt = reply_to.as_bytes();
    let body = WIRE_HDR + rt.len() + img_len; // payload do quadro (sem o prefixo)
    let mut frame = vec![0u8; 4 + body];
    let img_off = 4 + WIRE_HDR + rt.len();
    stream.read_exact(&mut frame[img_off..])?;
    let p_read = now_us();
    let p_dec = p_read; // nada a desempacotar desde 08/12

    // 4. CONFIGURAÇÃO (cache; relê só se o arquivo mudou)
    let models_registry = cached_json(&C_MODELS, std::path::Path::new(MODELS_JSON_PATH))
        .unwrap_or_else(|e| panic!("Erro ao ler/parsear {} (registro central de modelos): {}", MODELS_JSON_PATH, e));
    // 01/12: model_id do cliente = prioridade<<8 | modelo; o grafo é pelo modelo.
    let model_key = (req_model_id & 0xFF).to_string();
    let model_entry = match models_registry.get(&model_key) {
        Some(entry) => entry,
        None => {
            eprintln!("[ERRO] model_id {} não encontrado em {} — requisição {} descartada.", req_model_id, MODELS_JSON_PATH, request_id);
            return Err(std::io::Error::new(std::io::ErrorKind::NotFound, format!("model_id {} não cadastrado em models.json", req_model_id)));
        }
    };
    // dfg_path no models.json é relativo a resnet/; o handler roda em resnet/components/handler/.
    let graph_path = std::path::Path::new("../../").join(&model_entry.dfg_path);
    let graph = cached_json(&C_GRAPHS, &graph_path).unwrap_or_else(|e| {
        panic!("Erro ao ler/parsear o grafo '{}' do modelo '{}': {}", graph_path.display(), model_entry.name, e)
    });
    let first_step_node = graph.steps.first().expect("Erro: Grafo do modelo está vazio sem steps");
    let first_step = first_step_node.step;
    let first_kernel_type = first_step_node.kernel_type;
    // Tabela VIVA do sys (resnet/sys_test/routing_table.json), não uma cópia local.
    let routing = cached_json(&C_ROUTING, std::path::Path::new("../../sys_test/routing_table.json"))
        .unwrap_or_else(|e| panic!("Erro ao ler ../../sys_test/routing_table.json (tabela viva do sys): {}", e));
    let p_json = now_us();

    // 12/11: a requisição inteira segue a versão do corte que vale AGORA:
    // versão nos 16 bits altos do model_id (os grupos repassam intacto).
    let model_key_s = (req_model_id & 0xFFFF).to_string(); // 01/12: chave de rota (prioridade|modelo)
    let route_ver: u32 = routing.route_version.get(&model_key_s).copied().unwrap_or(0) & 0xFFFF;
    let ranges_now: Option<&Vec<StepRange>> = if route_ver > 0 {
        routing.step_routes_hist.get(&model_key_s).and_then(|h| h.get(&route_ver.to_string()))
    } else {
        None
    }
    .or_else(|| routing.step_routes.get(&model_key_s));
    let step_dest = ranges_now
        .and_then(|rs| rs.iter().find(|r| r.de <= first_step && first_step <= r.ate))
        .map(|r| r.no.clone());
    let wire_model_id = (req_model_id & 0xFFFF) | (route_ver << 16);
    // 01/12: rastreio da admissão (versão carimbada em cada requisição), pela thread de gravação.
    {
        let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        TRACE_W.get_or_init(|| bg::Writer::new("handler_trace.csv", ""))
            .line(format!("{},{},{},{},{}", ts, request_id, req_model_id & 0xFFFF, route_ver, wire_model_id));
    }
    let target_address = match step_dest {
        Some(d) => d,
        None => routing.table.get(&first_kernel_type)
            .cloned()
            .unwrap_or_else(|| panic!("Tipo de Kernel {} não encontrado na routing_table.json do sys", first_kernel_type)),
    };
    vprintln!("Despachando demanda {} (passo {}) para {}...", request_id, first_step, target_address);

    // 5. CABEÇALHO WOF2 (little-endian), escrito na frente da imagem:
    //   prefixo u32 BE | "WOF2" | request | model_id | passo atual | passo de origem (0)
    //   | tamanho reply_to u16 | tamanho kernels u16 (0) | reply_to | imagem
    let start_serialize = Instant::now();
    frame[0..4].copy_from_slice(&(body as u32).to_be_bytes());
    frame[4..8].copy_from_slice(WIRE_MAGIC);
    frame[8..12].copy_from_slice(&request_id.to_le_bytes());
    frame[12..16].copy_from_slice(&wire_model_id.to_le_bytes());
    frame[16..20].copy_from_slice(&first_step.to_le_bytes());
    frame[20..24].copy_from_slice(&0u32.to_le_bytes());
    frame[24..26].copy_from_slice(&(rt.len() as u16).to_le_bytes());
    frame[26..28].copy_from_slice(&0u16.to_le_bytes());
    frame[28..28 + rt.len()].copy_from_slice(rt);
    let serialize_ms = start_serialize.elapsed().as_micros() as f64 / 1000.0;
    let p_ser = now_us();

    let start_send = Instant::now();
    let mut target_stream = TcpStream::connect(&target_address)?;
    let _ = target_stream.set_nodelay(true);
    let p_conn = now_us();
    target_stream.write_all(&frame)?; // prefixo + quadro numa escrita só
    target_stream.flush()?;
    let p_written = now_us();

    // AGUARDA O ACK DA CAIXA DE ENTRADA
    let mut ack_buf = [0u8; 1];
    let _ = target_stream.read(&mut ack_buf);
    let p_ack = now_us();
    if prof {
        PROF_W.get_or_init(|| bg::Writer::new("../../sys_test/prof_handler.csv",
            "req,model,in_bytes,out_bytes,t_accept,t_hdr,t_read,t_dec,t_json,t_ser,t_conn,t_written,t_ack"))
            .line(format!("{},{},{},{},{},{},{},{},{},{},{},{},{}", request_id, req_model_id, p_in_bytes,
                frame.len(), p_accept, p_hdr, p_read, p_dec, p_json, p_ser, p_conn, p_written, p_ack));
    }
    let send_ms = start_send.elapsed().as_micros() as f64 / 1000.0;
    let total_time_ms = start_total.elapsed().as_micros() as f64 / 1000.0;
    vprintln!("Despachado ({} bytes | cabeçalho {:.3} ms | envio {:.3} ms | total {:.3} ms)", frame.len(), serialize_ms, send_ms, total_time_ms);
    Ok(())
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = env::args().collect();
    let port = args.get(1).map(|s| s.as_str()).unwrap_or("8050"); // era 8090, agora é o kernel_10 (sigmoid_gpu)
    let ip = args.get(2).map(|s| s.as_str()).unwrap_or("0.0.0.0");

    let bind_addr = format!("{}:{}", ip, port);
    let listener = TcpListener::bind(&bind_addr)?;

    println!("Servidor Receptor iniciado e ouvindo em {}", bind_addr);

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                vprintln!("New connection received!");
                if let Err(e) = handle_client(stream) {
                    eprintln!("Error handling client: {:?}", e);
                }
            }
            Err(e) => {
                eprintln!("Connection failed: {:?}", e);
            }
        }
        vprintln!("Waiting for new incoming requests...");
    }

    Ok(())
}