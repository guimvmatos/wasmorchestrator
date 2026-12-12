// 05/11 — CAIXA DE ENTRADA (relay) por grupo, para acabar com o travamento
// entre grupos.
//
// O problema: cada grupo (componente WASM) tem uma thread só. Ele aceita uma
// conexão, lê a mensagem, processa e, quando o próximo kernel está em outro
// grupo, CONECTA e ENVIA para ele e espera o "ack" (o outro lado fechar a
// conexão depois de ler tudo). Enquanto envia, ele não aceita nada. Se o
// grupo A está enviando para B e, ao mesmo tempo, B está enviando para A,
// os dois esperam um pelo outro para sempre. Acontece com 2+ requisições em
// voo (vários clients) e com modelos que ramificam entre grupos (YOLO).
//
// A correção: o endereço público do grupo (o que vai na routing_table) passa
// a ser esta caixa de entrada, que roda no sys (processo nativo, com
// threads). Ela SEMPRE aceita na hora, lê a mensagem inteira, devolve o ack e
// guarda numa fila. Uma thread de entrega passa as mensagens, uma por vez e
// na ordem de chegada, para o grupo, na porta interna dele. Assim quem envia
// nunca fica esperando um grupo ocupado, e o ciclo de espera não se forma.
// Nada muda no componente WASM, no handler nem no client.
//
// 09/11 (item 3): conexões persistentes + fila com limite.
// - Ack = 1 byte (0x06) por quadro, e a conexão continua aberta para o
//   próximo quadro (a caixa de saída dos grupos reaproveita a conexão).
//   Quem envia um quadro só e fecha (handler, grupo antigo) continua
//   funcionando: lê o byte (ou o fechamento) e vai embora; aqui o EOF encerra
//   a thread daquela conexão.
// - Fila com limite (WASMORCH_RELAY_QUEUE, padrão 256 quadros): quando cheia,
//   o ack só sai quando abrir espaço — backpressure para quem envia, em vez
//   de memória sem limite. Cuidado: com dois grupos se enviando e as DUAS
//   filas cheias, volta a poder travar; por isso o limite padrão é folgado.

use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

// ===== 07/12: perfil da caixa de entrada =====
// Com o arquivo `prof_on` no diretório do sys (conferido no máximo a cada
// 500 ms), cada quadro gera uma linha em prof_relay.csv: chegada do primeiro
// byte, fim da leitura, entrada e saída da fila, conexão com o grupo, fim da
// escrita e ack. Linhas montadas e gravadas por uma thread à parte, com buffer.
mod prof {
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    static ON: AtomicBool = AtomicBool::new(false);
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static TX: OnceLock<Mutex<Sender<String>>> = OnceLock::new();

    pub fn now_us() -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_micros() as u64).unwrap_or(0)
    }

    pub fn on() -> bool {
        let ms = now_us() / 1000;
        if ms.saturating_sub(LAST_MS.load(Ordering::Relaxed)) > 500 {
            LAST_MS.store(ms, Ordering::Relaxed);
            ON.store(std::path::Path::new("prof_on").exists(), Ordering::Relaxed);
        }
        ON.load(Ordering::Relaxed)
    }

    pub fn line(l: String) {
        let tx = TX.get_or_init(|| {
            let (tx, rx) = channel::<String>();
            std::thread::spawn(move || {
                let path = "prof_relay.csv";
                let new = std::fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
                let Ok(f) = std::fs::OpenOptions::new().create(true).append(true).open(path) else { return };
                let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
                if new {
                    let _ = writeln!(w, "port,req,step,bytes,t_first,t_read,t_enq,t_deq,t_conn,t_written,t_acked");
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
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }
            });
            Mutex::new(tx)
        });
        if let Ok(t) = tx.lock() {
            let _ = t.send(l);
        }
    }

    /// request e passo do quadro (08/12: binário WOF2, little-endian):
    /// msg = u32 BE tamanho | "WOF2" | request u32 | model_id u32 | passo u32 | ...
    pub fn req_step(msg: &[u8]) -> (u32, u32) {
        if msg.len() < 20 || &msg[4..8] != b"WOF2" {
            return (0, 0);
        }
        let u = |o: usize| u32::from_le_bytes([msg[o], msg[o + 1], msg[o + 2], msg[o + 3]]);
        (u(8), u(16))
    }
}

pub struct Relay {
    stop: Arc<AtomicBool>,
    pending: Arc<AtomicUsize>,
    public_addr: String,
}

/// 09/11: TCP_QUICKACK. Nas conexões persistentes, o remetente (componente
/// WASM; o WASI não tem TCP_NODELAY) fica com o algoritmo de Nagle ligado e
/// segura o último pedaço do quadro até receber o ACK do anterior; o Linux
/// aqui adia esse ACK em até 40 ms (delayed ACK). Medido no notebook: ack_wait
/// p99 = 40,5 ms com conexão persistente contra 0,34 ms com conexão nova (que
/// começa em modo quickack). Ligar o quickack antes de cada leitura faz este
/// lado confirmar na hora. O kernel desliga o modo sozinho, por isso é a cada
/// leitura.
#[cfg(target_os = "linux")]
fn quickack(s: &TcpStream) {
    use std::os::unix::io::AsRawFd;
    let one: libc::c_int = 1;
    unsafe {
        libc::setsockopt(
            s.as_raw_fd(),
            libc::IPPROTO_TCP,
            libc::TCP_QUICKACK,
            &one as *const libc::c_int as *const libc::c_void,
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}
#[cfg(not(target_os = "linux"))]
fn quickack(_s: &TcpStream) {}

/// Lê um quadro inteiro: u32 BE com o tamanho + o conteúdo. Devolve os bytes
/// já com o prefixo, prontos para reenviar sem mexer. `pending` sobe assim
/// que o tamanho chega (há um quadro a caminho) — uma conexão persistente
/// parada, esperando o próximo quadro, não conta como pendente.
fn read_frame(s: &mut TcpStream, pending: &AtomicUsize) -> io::Result<(Vec<u8>, u64)> {
    let mut len_buf = [0u8; 4];
    quickack(s);
    s.read_exact(&mut len_buf)?;
    let t_first = prof::now_us(); // 07/12
    pending.fetch_add(1, Ordering::SeqCst);
    quickack(s);
    let len = u32::from_be_bytes(len_buf) as usize;
    let mut msg = vec![0u8; 4 + len];
    msg[..4].copy_from_slice(&len_buf);
    // Lê em pedaços religando o quickack: o kernel pode voltar ao modo
    // "adiado" no meio de um quadro grande.
    let mut off = 4;
    while off < msg.len() {
        let end = (off + 256 * 1024).min(msg.len());
        if let Err(e) = s.read_exact(&mut msg[off..end]) {
            pending.fetch_sub(1, Ordering::SeqCst);
            return Err(e);
        }
        quickack(s);
        off = end;
    }
    Ok((msg, t_first))
}

/// Entrega um quadro ao grupo e espera o ack dele.
/// 11/12 (T2): conexão persistente com o grupo. O grupo responde 1 byte
/// (0x06) por quadro e deixa a conexão aberta; a próxima entrega reaproveita
/// a mesma conexão (sem connect + accept por quadro). Compatível com grupo
/// antigo (fecha a conexão = ack): numa conexão NOVA, EOF conta como entregue
/// e a conexão é descartada. Numa conexão REAPROVEITADA, EOF/erro antes do
/// ack = não entregue (grupo reiniciou?) -> erro, e a tentativa seguinte
/// abre conexão nova.
fn deliver(conn: &mut Option<TcpStream>, inner_addr: &str, msg: &[u8]) -> io::Result<(u64, u64)> {
    let reused = conn.is_some();
    if conn.is_none() {
        let s = TcpStream::connect(inner_addr)?;
        let _ = s.set_nodelay(true);
        *conn = Some(s);
    }
    let t_conn = prof::now_us(); // 07/12 (11/12: com conexão reaproveitada, = início do envio)
    let s = conn.as_mut().unwrap();
    let res: io::Result<(u64, bool)> = (|| {
        s.write_all(msg)?;
        s.flush()?;
        let t_written = prof::now_us();
        let mut ack = [0u8; 1];
        loop {
            match s.read(&mut ack) {
                Ok(0) => return Ok((t_written, true)),  // fechou (grupo antigo)
                Ok(_) => return Ok((t_written, false)), // ack de 1 byte (grupo novo)
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    })();
    match res {
        Ok((t_written, closed)) => {
            if closed {
                *conn = None;
                if reused {
                    return Err(io::Error::new(io::ErrorKind::ConnectionReset, "grupo fechou a conexão reaproveitada antes do ack"));
                }
            }
            Ok((t_conn, t_written))
        }
        Err(e) => {
            *conn = None;
            // conexão nova + reset depois de ler = comportamento antigo (shutdown do grupo): entregue
            if !reused && e.kind() == io::ErrorKind::ConnectionReset {
                return Ok((t_conn, prof::now_us()));
            }
            Err(e)
        }
    }
}

impl Relay {
    /// Abre `bind_ip:public_port` e repassa tudo para `inner_addr`.
    pub fn start(bind_ip: &str, public_port: u16, inner_addr: String, label: String) -> io::Result<Relay> {
        let listener = TcpListener::bind((bind_ip, public_port))?;
        let stop = Arc::new(AtomicBool::new(false));
        let pending = Arc::new(AtomicUsize::new(0));
        let cap: usize = std::env::var("WASMORCH_RELAY_QUEUE").ok()
            .and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(256);
        let (tx, rx) = mpsc::sync_channel::<(Vec<u8>, [u64; 3])>(cap); // 07/12: + (primeiro byte, lido, enfileirado)

        // Entrega: uma thread, ordem de chegada.
        {
            let stop = stop.clone();
            let pending = pending.clone();
            let label = label.clone();
            std::thread::spawn(move || {
                let mut conn: Option<TcpStream> = None; // 11/12 (T2): conexão persistente com o grupo
                for (msg, tq) in rx {
                    let t_deq = prof::now_us(); // 07/12
                    let mut tries = 0u32;
                    loop {
                        match deliver(&mut conn, &inner_addr, &msg) {
                            Ok((t_conn, t_written)) => {
                                let t_acked = prof::now_us();
                                if prof::on() {
                                    let (req, step) = prof::req_step(&msg);
                                    prof::line(format!("{},{},{},{},{},{},{},{},{},{},{}", public_port, req, step, msg.len(),
                                        tq[0], tq[1], tq[2], t_deq, t_conn, t_written, t_acked));
                                }
                                break;
                            }
                            Err(e) => {
                                if stop.load(Ordering::SeqCst) {
                                    break;
                                }
                                tries += 1;
                                if tries >= 250 {
                                    eprintln!("[RELAY {}] desisti de entregar {} bytes para {}: {}", label, msg.len(), inner_addr, e);
                                    break;
                                }
                                std::thread::sleep(Duration::from_millis(20));
                            }
                        }
                    }
                    pending.fetch_sub(1, Ordering::SeqCst);
                }
            });
        }

        // Aceitação: uma thread; cada conexão é lida numa thread própria, para
        // um remetente lento não segurar os outros.
        {
            let stop = stop.clone();
            let pending = pending.clone();
            std::thread::spawn(move || {
                for conn in listener.incoming() {
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let mut s = match conn {
                        Ok(s) => s,
                        Err(_) => continue,
                    };
                    let tx = tx.clone();
                    let pending = pending.clone();
                    std::thread::spawn(move || {
                        let _ = s.set_nodelay(true);
                        // Vários quadros por conexão, até o outro lado fechar.
                        loop {
                            match read_frame(&mut s, &pending) {
                                Ok((msg, t_first)) => {
                                    // Guarda (bloqueia se a fila estiver cheia) e só
                                    // então confirma: o ack significa "está aqui".
                                    let t_read = prof::now_us(); // 07/12
                                    if tx.send((msg, [t_first, t_read, prof::now_us()])).is_err() {
                                        pending.fetch_sub(1, Ordering::SeqCst);
                                        let _ = s.shutdown(Shutdown::Both);
                                        break;
                                    }
                                    if s.write_all(&[0x06]).is_err() {
                                        break;
                                    }
                                }
                                Err(_) => {
                                    // EOF (remetente fechou) ou erro: fim desta conexão
                                    // (read_frame já desfez o pending, se tinha subido).
                                    break;
                                }
                            }
                        }
                    });
                }
                // listener e tx saem de escopo aqui: a porta pública fecha e,
                // quando as leituras em curso terminam, a thread de entrega sai.
            });
        }

        Ok(Relay {
            stop,
            pending,
            public_addr: format!("{}:{}", bind_ip, public_port),
        })
    }

    /// Mensagens recebidas e ainda não entregues ao grupo.
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::SeqCst)
    }

    /// Fecha a porta pública (acorda a thread de aceitação com uma conexão vazia).
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(&self.public_addr);
    }
}
