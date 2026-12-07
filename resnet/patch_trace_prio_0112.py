#!/usr/bin/env python3
"""patch_trace_prio_0112.py — 01/12: rastreio por requisição + prioridade no model_id.

model_id (u32) = versão do corte (16 bits altos) | prioridade (8 bits) | modelo (8 bits baixos).
  - grafo / models.json: modelo = model_id & 0xFF
  - chave de rota (route_version, step_routes, step_routes_hist): model_id & 0xFFFF
    (prioridade 0 -> chave igual ao modelo, como antes; prioridade 1 do R18F -> "262")

Uso (de resnet/):
  python3 patch_trace_prio_0112.py receiver components/receiver/dynamic_builder_gpu/build_custom.py
  python3 patch_trace_prio_0112.py handler  components/handler/src/main.rs
  python3 patch_trace_prio_0112.py sys      sys_test/src/main.rs
Cada alvo é conferido (cada trecho tem de aparecer exatamente 1 vez) antes de gravar.
"""
import sys


def patch(path, reps, marker):
    s = open(path).read()
    if marker in s:
        sys.exit(f"{path}: já tem o patch de 01/12 (achei {marker!r}); nada feito")
    for a, b in reps:
        n = s.count(a)
        if n != 1:
            sys.exit(f"{path}: trecho aparece {n} vez(es), esperado 1:\n{a[:200]}")
        s = s.replace(a, b)
    open(path, "w").write(s)
    print(f"{path}: patch 01/12 ok ({len(reps)} trechos)")


# ---------------- receiver (template f-string do build_custom.py: chaves dobradas) ----------------
RECEIVER = [
    # 1. estado do rastreio por requisição
    ("""    static LOG_BUF: RefCell<Vec<String>> = RefCell::new(Vec::new());
}}
""", """    static LOG_BUF: RefCell<Vec<String>> = RefCell::new(Vec::new());
}}

// 01/12: rastreio. Toda linha do log leva o model_id cru da requisição
// (versão<<16 | prioridade<<8 | modelo), a versão, a chave de rota, o nó
// (ip:porta pública deste grupo) e se a versão carimbada faltou no histórico.
thread_local! {{
    static TRACE_MID: std::cell::Cell<u32> = std::cell::Cell::new(0);
    static TRACE_MISS: std::cell::Cell<bool> = std::cell::Cell::new(false);
}}
"""),
    # 2. log_push acrescenta os campos
    ("""fn log_push(line: String) {{
    LOG_BUF.with(|b| b.borrow_mut().push(line));
}}
""", """fn log_push(line: String) {{
    let line = match serde_json::from_str::<serde_json::Value>(&line) {{
        Ok(serde_json::Value::Object(mut o)) => {{
            let mid = TRACE_MID.with(|c| c.get());
            o.insert("mid".to_string(), serde_json::json!(mid));
            o.insert("ver".to_string(), serde_json::json!(mid >> 16));
            o.insert("key".to_string(), serde_json::json!(mid & 0xFFFF));
            o.insert("node".to_string(), serde_json::json!(SELF_ADDR.with(|a| a.borrow().clone())));
            o.insert("ver_miss".to_string(), serde_json::json!(TRACE_MISS.with(|c| c.get())));
            serde_json::Value::Object(o).to_string()
        }}
        _ => line,
    }};
    LOG_BUF.with(|b| b.borrow_mut().push(line));
}}
"""),
    # 3. versão faltando no histórico: marca (antes caía calada na rota atual)
    ("""    let m = (model_id & 0xFFFF).to_string();
    let v = model_id >> 16;
    let hist = if v > 0 {{ routing.step_routes_hist.get(&m).and_then(|h| h.get(&v.to_string())) }} else {{ None }};
""", """    // 01/12: chave de rota = prioridade<<8 | modelo (16 bits baixos); versão nos 16 altos.
    let m = (model_id & 0xFFFF).to_string();
    let v = model_id >> 16;
    let hist = if v > 0 {{ routing.step_routes_hist.get(&m).and_then(|h| h.get(&v.to_string())) }} else {{ None }};
    if v > 0 && hist.is_none() {{
        TRACE_MISS.with(|c| c.set(true));
    }}
"""),
    # 4. início de cada requisição: guarda o model_id cru
    ("""        let mut input_img: WitData = decode_frame(&buffer);
""", """        let mut input_img: WitData = decode_frame(&buffer);
        TRACE_MID.with(|c| c.set(input_img.model_id)); // 01/12
        TRACE_MISS.with(|c| c.set(false));
"""),
    # 5. grafo pelo modelo (8 bits baixos), não pela chave de rota
    ("""        let graph = graphs.get(&(input_img.model_id & 0xFFFF)).unwrap_or_else(|| {{
            panic!("model_id {{}} não encontrado no registro de grafos (models.json)", input_img.model_id & 0xFFFF)""",
     """        let graph = graphs.get(&(input_img.model_id & 0xFF)).unwrap_or_else(|| {{
            panic!("model_id {{}} não encontrado no registro de grafos (models.json)", input_img.model_id & 0xFF)"""),
]

# ---------------- handler ----------------
HANDLER = [
    ("""    let model_key = client_req.model_id.to_string();
""", """    // 01/12: model_id do cliente = prioridade<<8 | modelo; o grafo é pelo modelo.
    let model_key = (client_req.model_id & 0xFF).to_string();
"""),
    ("""    let model_key_s = client_req.model_id.to_string();
""", """    let model_key_s = (client_req.model_id & 0xFFFF).to_string(); // 01/12: chave de rota (prioridade|modelo)
"""),
    ("""    data.model_id = (client_req.model_id & 0xFFFF) | (route_ver << 16);
""", """    data.model_id = (client_req.model_id & 0xFFFF) | (route_ver << 16);
    // 01/12: rastreio da admissão (versão carimbada em cada requisição).
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("handler_trace.csv") {
        let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        let _ = writeln!(f, "{},{},{},{},{}", ts, data.request, client_req.model_id & 0xFFFF, route_ver, data.model_id);
    }
"""),
]

# ---------------- sys ----------------
SYS = [
    ("""    let dfg_rel = reg.get(model).and_then(|e| e.get("dfg_path")).and_then(|p| p.as_str())
""", """    // 01/12: a chave de rota pode trazer prioridade (prioridade<<8 | modelo); o DFG é do modelo.
    let base_key = model.parse::<u32>().map(|m| (m & 0xFF).to_string()).unwrap_or_else(|_| model.to_string());
    let dfg_rel = reg.get(base_key.as_str()).and_then(|e| e.get("dfg_path")).and_then(|p| p.as_str())
"""),
]

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("receiver", "handler", "sys"):
        sys.exit(__doc__)
    tgt, path = sys.argv[1], sys.argv[2]
    reps = {"receiver": RECEIVER, "handler": HANDLER, "sys": SYS}[tgt]
    marker = {"receiver": "TRACE_MID", "handler": "handler_trace.csv", "sys": "base_key"}[tgt]
    patch(path, reps, marker)
