#!/usr/bin/env python3
"""ort_split.py — baseline T5: o mesmo corte por camada, mas com ONNX Runtime (14/11).

Cada nó roda um servidor Python com sessões do ORT para os SEGMENTOS do modelo
(submodelos extraídos do .onnx nos pontos de corte). Um controlador troca o corte
ao vivo em duas fases (prepara → grava), como o cut_ctl.py do nosso sistema, e o
cliente mede a latência de cada requisição. Serve para comparar, no mesmo cenário:
  - custo de trocar o corte (aqui: abrir sessões do ORT; no nosso: nada ou montar grupo);
  - memória por nó (sessões abertas);
  - latência por configuração e corretude.

Modos do nó:
  --mode preload  (B3) abre na partida as sessões de TODOS os segmentos de todos os
                  cortes do roteiro (troca rápida, mais memória);
  --mode reload   (B2) só abre as sessões quando o corte pede (troca lenta, menos
                  memória); guarda as do corte atual e do anterior.
  run --naive     (B2 ingênuo) sem fase de preparo: grava o corte e cada nó abre a
                  sessão na 1ª requisição que precisar (a requisição espera).

Rode de dentro de resnet/sys_test/ (usa ../models.json e os DFGs para achar os pontos).

  python3 ort_split.py node   --self IP:19080 --model 6 --onnx ../test_onnx/resnet18-v1-7.onnx --mode preload --roteiro roteiro_x3.txt
  python3 ort_split.py run    roteiro_x3.txt --nodes IP1:19080,IP2:19080        (o 1º nó é a entrada)
  python3 ort_split.py client --entry IP1:19080 --model 6 --input ../components/client/input_image2.bin --reps 2000 --csv t5.csv --label X
  python3 ort_split.py show   --nodes IP1:19080,IP2:19080

O roteiro é o mesmo do cut_ctl.py; endereços :18080 viram :19080 (--map 18080:19080).
"""
import argparse
import csv
import json
import os
import queue
import socket
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_DIR = "ort_split_models"


# ---------------------------------------------------------------- protocolo
def send_frame(sock, header, payload=b""):
    h = json.dumps(header).encode()
    sock.sendall(struct.pack(">I", len(h)) + h + struct.pack(">I", len(payload)) + payload)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        c = sock.recv(n - len(buf))
        if not c:
            raise ConnectionError("conexão fechada")
        buf += c
    return bytes(buf)


def recv_frame(sock):
    hl = struct.unpack(">I", recv_exact(sock, 4))[0]
    header = json.loads(recv_exact(sock, hl))
    pl = struct.unpack(">I", recv_exact(sock, 4))[0]
    payload = recv_exact(sock, pl) if pl else b""
    return header, payload


def request(addr, header, payload=b"", timeout=600):
    host, port = addr.rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=timeout) as s:
        send_frame(s, header, payload)
        return recv_frame(s)[0]


class Outbox:
    """Conexões persistentes por destino (como a caixa de saída do nosso sistema)."""

    def __init__(self):
        self.socks = {}
        self.lock = threading.Lock()

    def send(self, addr, header, payload):
        with self.lock:
            for attempt in (0, 1):
                s = self.socks.get(addr)
                try:
                    if s is None:
                        host, port = addr.rsplit(":", 1)
                        s = socket.create_connection((host, int(port)), timeout=60)
                        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        self.socks[addr] = s
                    send_frame(s, header, payload)
                    return
                except OSError:
                    self.socks.pop(addr, None)
                    if attempt:
                        raise


# ---------------------------------------------------------------- cortes → segmentos
def load_dfg(model_id):
    sys.path.insert(0, HERE)
    import fase3_table as ft
    name, steps = ft.load_dfg(int(model_id))
    return ft, name, steps


def cut_tensors(model_id, onnx_path, cuts):
    """Ponto de corte k (passo do DFG) → nome do tensor do ONNX que atravessa."""
    import onnx
    ft, _, steps = load_dfg(model_id)
    by_id = {st["step"]: st for st in steps}
    valid = {k for k, *_ in ft.valid_cuts(steps)}
    m = onnx.load(onnx_path, load_external_data=False)
    node_out = {n.name: n.output[0] for n in m.graph.node}
    tensors = set(o for n in m.graph.node for o in n.output)
    out = []
    for k in cuts:
        if k not in valid:
            sys.exit(f"passo {k} não é corte válido do modelo {model_id}")
        srcs = [st["step"] for st in steps if st["step"] <= k and any(n > k for n in st["next_steps"])]
        name = by_id[srcs[0]]["name"]
        t = node_out.get(name) or (name if name in tensors else None)
        if t is None:
            sys.exit(f"não achei no ONNX o tensor do passo {srcs[0]} ({name})")
        out.append(t)
    return out, [i.name for i in m.graph.input if i.name not in {x.name for x in m.graph.initializer}][0], m.graph.output[0].name


def seg_path(model_id, cuts, seg):
    tag = "none" if not cuts else "-".join(map(str, cuts))
    return os.path.join(SPLIT_DIR, f"m{model_id}_c{tag}_s{seg}.onnx")


def ensure_segments(model_id, onnx_path, cuts):
    """Extrai (uma vez, em disco) os segmentos do corte. Corte vazio = modelo inteiro."""
    import onnx
    import onnx.utils
    import onnx.shape_inference
    os.makedirs(SPLIT_DIR, exist_ok=True)
    if not cuts:
        p = seg_path(model_id, (), 0)
        if not os.path.exists(p):
            import shutil
            shutil.copyfile(onnx_path, p)
        return [p]
    ts, inp, outp = cut_tensors(model_id, onnx_path, cuts)
    bounds = [inp] + ts + [outp]
    paths = []
    base = None
    for i in range(len(bounds) - 1):
        p = seg_path(model_id, cuts, i)
        if not os.path.exists(p):
            if base is None:
                # ONNX antigos (IR 3) listam os pesos como entradas do grafo; tira-os
                # das entradas (IR >= 4) para o extrator não quebrar.
                base = onnx.load(onnx_path)
                inits = {x.name for x in base.graph.initializer}
                keep = [x for x in base.graph.input if x.name not in inits]
                del base.graph.input[:]
                base.graph.input.extend(keep)
                base.ir_version = max(base.ir_version, 4)
                base = onnx.shape_inference.infer_shapes(base)
            sub = onnx.utils.Extractor(base).extract_model([bounds[i]], [bounds[i + 1]])
            onnx.save(sub, p)
        paths.append(p)
    return paths


def parse_roteiro(path, portmap):
    a, b = portmap.split(":")
    steps = []
    for raw in open(path):
        line, _, label = raw.partition("#")
        tok = line.split()
        if not tok:
            continue
        pts = () if tok[2] == "none" else tuple(sorted(int(x) for x in tok[2].split(",")))
        owners = [g.replace(":" + a, ":" + b) for g in tok[3:]]
        steps.append((float(tok[0]), int(tok[1]), pts, owners, label.strip()))
    return steps


def rss_mb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return -1


# ---------------------------------------------------------------- nó
class Node:
    def __init__(self, a):
        import onnxruntime as ort
        self.ort = ort
        self.a = a
        self.me = a.self_addr
        self.model = a.model
        self.onnx = a.onnx
        self.sessions = {}          # (cuts, seg) -> sessão
        self.versions = {}          # ver -> (cuts, owners)
        self.cur = None             # versão atual (quem é entrada usa)
        self.order = []             # versões na ordem em que foram gravadas
        self.lock = threading.Lock()
        self.work = queue.Queue()
        self.out = Outbox()
        so = ort.SessionOptions()
        if a.threads:
            so.intra_op_num_threads = a.threads
        self.so = so
        self.prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if a.ep == "cuda" else ["CPUExecutionProvider"]
        # sem corte: modelo inteiro no nó de entrada (registrado como versão 0)
        self.versions[0] = ((), [self.me])
        self.cur = 0
        if a.mode == "preload" and a.roteiro:
            t0 = time.time()
            for _, mid, pts, owners, _ in parse_roteiro(a.roteiro, a.map):
                if mid != self.model:
                    continue
                for seg, p in enumerate(ensure_segments(self.model, self.onnx, pts)):
                    self.open_session(pts, seg)
            self.open_session((), 0)
            print(f"[preload] {len(self.sessions)} sessões abertas em {1000 * (time.time() - t0):.0f} ms; RSS {rss_mb():.0f} MB", flush=True)

    def open_session(self, cuts, seg):
        key = (tuple(cuts), seg)
        if key in self.sessions:
            return 0.0
        p = ensure_segments(self.model, self.onnx, tuple(cuts))[seg]
        t0 = time.time()
        s = self.ort.InferenceSession(p, sess_options=self.so, providers=self.prov)
        dt = 1000 * (time.time() - t0)
        self.sessions[key] = s
        return dt

    # ---- controle
    def prepare(self, ver, cuts, owners):
        cuts = tuple(cuts)
        t0 = time.time()
        loaded = []
        for seg, own in enumerate(owners):
            if own == self.me:
                ms = self.open_session(cuts, seg)
                if ms:
                    loaded.append([seg, round(ms, 1)])
        with self.lock:
            self.versions[ver] = (cuts, owners)
        return {"ok": True, "node": self.me, "prepare_ms": round(1000 * (time.time() - t0), 1),
                "opened": loaded, "sessions": len(self.sessions), "rss_mb": round(rss_mb())}

    def commit(self, ver, cuts=None, owners=None):
        with self.lock:
            if cuts is not None and ver not in self.versions:
                self.versions[ver] = (tuple(cuts), owners)
            self.cur = ver
            self.order.append(ver)
            if self.a.mode == "reload":
                keep = set(self.order[-2:]) | {0}
                need = set()
                for v in keep:
                    if v in self.versions:
                        cuts, owners = self.versions[v]
                        need |= {(cuts, i) for i, o in enumerate(owners) if o == self.me}
                for k in list(self.sessions):
                    if k not in need and k != ((), 0):
                        del self.sessions[k]
        return {"ok": True, "node": self.me, "sessions": len(self.sessions), "rss_mb": round(rss_mb())}

    # ---- dados
    def handle_req(self, h, payload):
        import numpy as np
        if h.get("ver", -1) < 0:            # chegou do cliente: carimba a versão atual
            with self.lock:
                h["ver"] = self.cur
            h["seg"] = 0
        cuts, owners = self.versions[h["ver"]]
        x = np.frombuffer(payload, dtype=np.float32).reshape(h["shape"])
        while True:
            seg = h["seg"]
            if owners[seg] != self.me:
                self.out.send(owners[seg], h, x.tobytes())
                return
            key = (cuts, seg)
            if key not in self.sessions:     # versão antiga já descartada (reload): reabre
                self.open_session(cuts, seg)
            s = self.sessions[key]
            x = s.run(None, {s.get_inputs()[0].name: x})[0].astype(np.float32)
            h["shape"] = list(x.shape)
            if seg + 1 >= len(owners):
                self.out.send(h["reply_to"], {"req": h["req"], "ver": h["ver"], "shape": h["shape"]}, x.tobytes())
                return
            h["seg"] = seg + 1

    def worker(self):
        while True:
            h, p = self.work.get()
            try:
                self.handle_req(h, p)
            except Exception as e:  # noqa: BLE001
                print(f"[ERRO] req {h.get('req')}: {e}", flush=True)

    def serve_conn(self, c):
        try:
            while True:
                h, p = recv_frame(c)
                op = h.get("op")
                if op == "req":
                    self.work.put((h, p))
                elif op == "prepare":
                    send_frame(c, self.prepare(h["ver"], h["cuts"], h["owners"]))
                elif op == "commit":
                    send_frame(c, self.commit(h["ver"], h.get("cuts"), h.get("owners")))
                elif op == "show":
                    send_frame(c, {"ok": True, "node": self.me, "cur": self.cur, "sessions": len(self.sessions),
                                   "rss_mb": round(rss_mb()), "mode": self.a.mode})
        except (ConnectionError, OSError):
            pass
        finally:
            c.close()

    def run(self):
        threading.Thread(target=self.worker, daemon=True).start()
        host, port = self.me.rsplit(":", 1)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.a.bind or host, int(port)))
        srv.listen(64)
        print(f"[node] {self.me} modo={self.a.mode} ep={self.a.ep} threads={self.a.threads or 'padrão'} "
              f"sessões={len(self.sessions)} RSS={rss_mb():.0f} MB — ouvindo", flush=True)
        while True:
            c, _ = srv.accept()
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self.serve_conn, args=(c,), daemon=True).start()


# ---------------------------------------------------------------- controlador
def to_all(nodes, header):
    out = {}

    def one(n):
        try:
            out[n] = request(n, header)
        except Exception as e:  # noqa: BLE001
            out[n] = {"ok": False, "err": str(e)}

    th = [threading.Thread(target=one, args=(n,)) for n in nodes]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return out


def cmd_run(a):
    nodes = [n for n in a.nodes.split(",") if n]
    log = a.log
    new = not os.path.exists(log)
    f = open(log, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["t_start_ms", "t_prepared_ms", "t_committed_ms", "model", "points", "groups", "ok",
                    "prepare_ms_max", "opened", "rss_mb", "label"])
    ver = int(time.time()) % 100000
    steps = parse_roteiro(a.roteiro, a.map)
    print(f"roteiro com {len(steps)} trocas; log em {log}")
    for wait, mid, pts, owners, label in steps:
        time.sleep(wait)
        ver += 1
        if not pts:
            owners = [nodes[0]]
        t0 = time.time()
        if a.naive:
            # sem preparo: grava direto; quem não tem a sessão abre na 1ª requisição
            # (a requisição espera) — o "para e recarrega" ingênuo.
            prep = {n: {"ok": True} for n in nodes}
        else:
            prep = to_all(nodes, {"op": "prepare", "ver": ver, "cuts": list(pts), "owners": owners})
        t1 = time.time()
        ok = all(r.get("ok") for r in prep.values())
        if ok:
            com = to_all(nodes, {"op": "commit", "ver": ver, "cuts": list(pts), "owners": owners})
            ok = all(r.get("ok") for r in com.values())
        t2 = time.time()
        pmax = max((r.get("prepare_ms", 0) for r in prep.values()), default=0)
        opened = {n: r.get("opened") for n, r in prep.items() if r.get("opened")}
        rss = {n: r.get("rss_mb") for n, r in (com if ok else prep).items()}
        desc = "sem corte" if not pts else f"cortes {list(pts)} → {owners}"
        print(f"{time.strftime('%H:%M:%S')} modelo {mid}: {desc} [versão {ver}; prepara {1000 * (t1 - t0):.0f} ms "
              f"(sessões abertas: {opened or 'nenhuma'}), grava {1000 * (t2 - t1):.0f} ms] {'ok' if ok else 'FALHOU ' + str(prep)}",
              flush=True)
        w.writerow([int(t0 * 1000), int(t1 * 1000), int(t2 * 1000), mid, ",".join(map(str, pts)) or "none",
                    "|".join(owners), int(ok), round(pmax, 1), json.dumps(opened), json.dumps(rss), label])
        f.flush()
    print("fim do roteiro")


# ---------------------------------------------------------------- cliente
def local_ip_to(addr):
    host, port = addr.rsplit(":", 1)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((host, int(port)))
        return s.getsockname()[0]
    finally:
        s.close()


def cmd_client(a):
    import numpy as np
    x = np.fromfile(a.input, dtype=np.float32)
    shape = [1, 3, 224, 224] if x.size == 150528 else [1, 3, 640, 640]
    x = x.reshape(shape)
    lport = int(a.listen.rsplit(":", 1)[1])
    reply_to = f"{a.reply_ip or local_ip_to(a.entry)}:{lport}"
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", lport))
    srv.listen(16)
    replies = queue.Queue()

    def acceptor():
        while True:
            c, _ = srv.accept()

            def rd(c=c):
                try:
                    while True:
                        h, p = recv_frame(c)
                        replies.put((time.time(), h, p))
                except (ConnectionError, OSError):
                    c.close()

            threading.Thread(target=rd, daemon=True).start()

    threading.Thread(target=acceptor, daemon=True).start()
    out = Outbox()
    new = not os.path.exists(a.csv)
    f = open(a.csv, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["timestamp_ms", "label", "request", "model_id", "e2e_ms", "top1", "ver"])
    lat = []
    total = a.warmup + a.reps
    last = None
    for i in range(total):
        rid = a.request_id + i
        t0 = time.time()
        out.send(a.entry, {"op": "req", "req": rid, "ver": -1, "shape": shape, "reply_to": reply_to}, x.tobytes())
        while True:
            t1, h, p = replies.get(timeout=a.timeout)
            if h["req"] == rid:
                break
        e = 1000 * (t1 - t0)
        y = np.frombuffer(p, dtype=np.float32)
        last = y
        top1 = int(np.argmax(y)) if y.size == 1000 else ""
        tag = "warmup " if i < a.warmup else ""
        print(f"[{i + 1}/{total}] {tag}request {rid} -> e2e {e:.3f} ms (versão {h['ver']})", flush=True)
        if i >= a.warmup:
            lat.append(e)
            w.writerow([int(t1 * 1000), a.label, rid, a.model, round(e, 3), top1, h["ver"]])
    f.close()
    if last is not None:
        last.tofile(a.output)
    lat.sort()
    if lat:
        med = lat[len(lat) // 2]
        p99 = lat[int(0.99 * (len(lat) - 1))]
        print(f"\n=== LATÊNCIA E2E ({len(lat)} medidas) === mediana {med:.3f} ms | p99 {p99:.3f} ms | máx {lat[-1]:.3f} ms")
        print(f"saída da última requisição em {a.output}; CSV: {a.csv}")


def cmd_show(a):
    for n, r in to_all([x for x in a.nodes.split(",") if x], {"op": "show"}).items():
        print(n, json.dumps(r, ensure_ascii=False))


def main():
    if os.path.basename(os.getcwd()) != "sys_test":
        sys.exit("rode de dentro de resnet/sys_test/")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("node")
    n.add_argument("--self", dest="self_addr", required=True, help="IP:porta deste nó, como os outros o veem")
    n.add_argument("--bind", default="", help="IP para escutar (padrão: o de --self)")
    n.add_argument("--model", type=int, required=True)
    n.add_argument("--onnx", required=True)
    n.add_argument("--mode", choices=["preload", "reload"], required=True)
    n.add_argument("--roteiro", default="")
    n.add_argument("--map", default="18080:19080")
    n.add_argument("--threads", type=int, default=0)
    n.add_argument("--ep", choices=["cpu", "cuda"], default="cpu")
    r = sub.add_parser("run")
    r.add_argument("roteiro")
    r.add_argument("--nodes", required=True)
    r.add_argument("--map", default="18080:19080")
    r.add_argument("--log", default="t5_ctl_log.csv")
    r.add_argument("--naive", action="store_true", help="sem fase de preparo (para e recarrega na 1ª requisição)")
    c = sub.add_parser("client")
    c.add_argument("--entry", required=True)
    c.add_argument("--model", type=int, required=True)
    c.add_argument("--input", required=True)
    c.add_argument("--request-id", type=int, default=600000)
    c.add_argument("--reps", type=int, default=100)
    c.add_argument("--warmup", type=int, default=0)
    c.add_argument("--csv", default="t5.csv")
    c.add_argument("--label", default="t5")
    c.add_argument("--listen", default="0.0.0.0:19500")
    c.add_argument("--reply-ip", default="")
    c.add_argument("--output", default="output_t5.bin")
    c.add_argument("--timeout", type=float, default=120)
    s = sub.add_parser("show")
    s.add_argument("--nodes", required=True)
    sp = sub.add_parser("split")
    sp.add_argument("--model", type=int, required=True)
    sp.add_argument("--onnx", required=True)
    sp.add_argument("--cuts", required=True, help='"10,28" ou "none"')
    a = ap.parse_args()
    if a.cmd == "node":
        Node(a).run()
    elif a.cmd == "run":
        a.roteiro = a.roteiro
        cmd_run(a)
    elif a.cmd == "client":
        cmd_client(a)
    elif a.cmd == "show":
        cmd_show(a)
    elif a.cmd == "split":
        cuts = () if a.cuts == "none" else tuple(sorted(int(x) for x in a.cuts.split(",")))
        for p in ensure_segments(a.model, a.onnx, cuts):
            print(p, os.path.getsize(p))


if __name__ == "__main__":
    main()
