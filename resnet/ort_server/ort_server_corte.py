#!/usr/bin/env python3
"""ort_server_corte.py (14/12) — "Justo 2" do corte: ORT no lugar dos grupos, com corte.

Mesmo protocolo do grupo (WOF2 + ack de 1 byte), então client e handler não mudam.
Dois papéis, como os dois sys do ROAM:
  cabeca (127.0.0.1:18080, recebe do handler): sem corte roda o modelo inteiro e
          responde ao client; com corte k roda a parte 1 (passos 1..k) e manda o
          tensor do corte, em quadro WOF2 (passo = k+1), para a cauda.
  cauda  (127.0.0.2:18080): roda a parte 2 (passos k+1..fim) e responde ao client.
O corte ativo de cada modelo fica em sys_test/ort_corte_ativo.json ({"10": 8, "9": null});
a cabeça relê o arquivo quando ele muda (troca de corte sem reiniciar).
Sessões abertas na subida para todos os cortes (sem custo de abrir na medição).
Os submodelos são os mesmos do ort_corte.py (ort_split.ensure_segments, sys_test/ort_split_models);
o modelo inteiro usa a mesma limpeza (pesos fora das entradas do grafo).

Uso (de qualquer pasta; root):
  python3 ort_server_corte.py --papel cabeca --ip 127.0.0.1 --cauda 127.0.0.2:18080 --ep cpu --threads 4 --cortes "10:8,15,22,31;11:20,37,53,72;9:7,14,21,27;14:7,15" --csv X.csv
  python3 ort_server_corte.py --papel cauda  --ip 127.0.0.2 --ep cpu --threads 4 --cortes "..." --csv Y.csv
CSV por requisição (µs): req,model,corte,papel,t_conn,t_read,t_run0,t_run1,t_end
"""
import argparse, json, os, socket, struct, sys, time
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
SYS = os.path.abspath(os.path.join(AQUI, "..", "sys_test"))
ONNX = os.path.abspath(os.path.join(AQUI, "..", "test_onnx"))
sys.path.insert(0, SYS)
MODELOS = {10: "resnet18-v1-7.onnx", 11: "resnet50-v1-7.onnx", 9: "vgg16-bn-7.onnx", 14: "yolo26n.onnx"}
ATIVO = os.path.join(SYS, "ort_corte_ativo.json")
HDR = 24


def now_us():
    return time.time_ns() // 1000


def ler(s, n):
    b = bytearray(n); v = memoryview(b); i = 0
    while i < n:
        k = s.recv_into(v[i:], n - i)
        if k == 0:
            raise ConnectionError("conexão fechada no meio do quadro")
        i += k
    return b


def enviar(addr, corpo, ack):
    host, porta = addr.rsplit(":", 1)
    r = socket.create_connection((host, int(porta)))
    r.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    r.sendall(struct.pack(">I", len(corpo)) + corpo)
    if ack:
        ler(r, 1)
    r.close()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--papel", choices=["cabeca", "cauda"], required=True)
    a.add_argument("--ip", required=True)
    a.add_argument("--porta", type=int, default=18080)
    a.add_argument("--cauda", default="127.0.0.2:18080")
    a.add_argument("--ep", choices=["cpu", "webgpu", "cuda"], default="cpu")
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--vendor", type=int, default=0)
    a.add_argument("--cortes", required=True)
    a.add_argument("--csv", required=True)
    o = a.parse_args()
    import onnxruntime as ort
    o.csv = os.path.abspath(o.csv)
    os.chdir(SYS)  # ort_split_models fica em sys_test
    import ort_split as osp
    import onnx

    so = ort.SessionOptions()
    if o.threads:
        so.intra_op_num_threads = o.threads
        so.inter_op_num_threads = 1
    if o.ep == "webgpu":
        import onnxruntime_ep_webgpu as webgpu_ep
        ort.register_execution_provider_library("webgpu", webgpu_ep.get_library_path())
        devs = [d for d in ort.get_ep_devices() if d.ep_name == "WebGpuExecutionProvider"]
        if o.vendor:
            devs = [d for d in devs if d.device.vendor_id == o.vendor]
        if not devs:
            raise SystemExit("nenhum dispositivo WebGPU")
        so.add_provider_for_devices([devs[0]], {})
        print(f"[ORT] WebGPU em vendor={devs[0].device.vendor_id}")

    def abrir(p):
        if o.ep == "webgpu":
            s = ort.InferenceSession(p, so)
        elif o.ep == "cuda":
            s = ort.InferenceSession(p, so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            if s.get_providers()[0] != "CUDAExecutionProvider":
                raise SystemExit("CUDA não disponível (confira LD_LIBRARY_PATH do venv_ortgpu)")
        else:
            s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        i = s.get_inputs()[0]
        shape = [d if isinstance(d, int) else 1 for d in i.shape]
        s.run(None, {i.name: np.zeros(shape, np.float32)})
        return s, i.name, shape

    sess = {}  # (mid, corte|None, parte) -> sessão
    for bloco in o.cortes.split(";"):
        mid_s, cs = bloco.split(":")
        mid = int(mid_s); onnx_path = os.path.join(ONNX, MODELOS[mid])
        if o.papel == "cabeca":
            inteiro = os.path.join(osp.SPLIT_DIR, f"m{mid}_cnone_limpo.onnx")
            if not os.path.exists(inteiro):
                base = onnx.load(onnx_path)
                inits = {t.name for t in base.graph.initializer}
                keep = [t for t in base.graph.input if t.name not in inits]
                del base.graph.input[:]; base.graph.input.extend(keep)
                base.ir_version = max(base.ir_version, 4)
                onnx.save(base, inteiro)
            sess[(mid, None, 0)] = abrir(inteiro)
        for c in [int(x) for x in cs.split(",") if x]:
            p1, p2 = osp.ensure_segments(mid, onnx_path, (c,))
            sess[(mid, c, 0 if o.papel == "cabeca" else 1)] = abrir(p1 if o.papel == "cabeca" else p2)
        print(f"[ORT] {o.papel}: modelo {mid} pronto (cortes {cs})")

    ativo, mt = {}, None

    def corte_ativo(mid):
        nonlocal ativo, mt
        try:
            m = os.stat(ATIVO).st_mtime_ns
            if m != mt:
                ativo = json.load(open(ATIVO)); mt = m
        except FileNotFoundError:
            ativo = {}
        return ativo.get(str(mid))

    novo = not os.path.exists(o.csv)
    log = open(o.csv, "a", buffering=1)
    if novo:
        log.write("req,model,corte,papel,t_conn,t_read,t_run0,t_run1,t_end\n")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((o.ip, o.porta)); srv.listen(64)
    print(f"[ORT] {o.papel} ORT {ort.__version__} ep={o.ep} ouvindo em {o.ip}:{o.porta}")
    while True:
        c, _ = srv.accept()
        t_conn = now_us()
        try:
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            n = struct.unpack(">I", ler(c, 4))[0]
            buf = ler(c, n)
            c.sendall(b"\x01")
        finally:
            c.close()
        t_read = now_us()
        req, mid_raw, passo, origem = struct.unpack_from("<IIII", buf, 4)
        rl, kl = struct.unpack_from("<HH", buf, 20)
        reply_to = bytes(buf[HDR:HDR + rl]).decode()
        mid = mid_raw & 0xFF
        if o.papel == "cabeca":
            k = corte_ativo(mid)
            chave = (mid, k, 0) if k is not None else (mid, None, 0)
        else:
            k = passo - 1
            chave = (mid, k, 1)
        if chave not in sess:
            print(f"[ERRO] sem sessão para {chave}; requisição {req} descartada")
            continue
        s, nome, shape = sess[chave]
        x = np.frombuffer(buf, dtype="<f4", offset=HDR + rl + kl).reshape(shape)
        t_run0 = now_us()
        y = s.run(None, {nome: x})[0]
        t_run1 = now_us()
        out = np.ascontiguousarray(y, dtype="<f4").tobytes()
        rb = reply_to.encode()
        if o.papel == "cabeca" and k is not None:
            corpo = b"WOF2" + struct.pack("<IIIIHH", req, mid_raw, k + 1, k, len(rb), 0) + rb + out
            enviar(o.cauda, corpo, ack=True)
        else:
            corpo = b"WOF2" + struct.pack("<IIIIHH", req, mid_raw, passo, 0, 0, 0) + out
            enviar(reply_to, corpo, ack=False)
        t_end = now_us()
        log.write(f"{req},{mid},{'' if k is None else k},{o.papel},{t_conn},{t_read},{t_run0},{t_run1},{t_end}\n")


if __name__ == "__main__":
    main()
