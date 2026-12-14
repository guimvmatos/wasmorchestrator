#!/usr/bin/env python3
"""11/12 — ORT no lugar do grupo ("Justo 2").

Fica na porta do grupo (padrão 18080) e fala o mesmo protocolo do grupo, então
client e handler NÃO mudam:
  handler -> [u32 BE tamanho] "WOF2" | request u32 | model_id u32 | passo u32 | origem u32
             | len(reply_to) u16 | len(kernels) u16 | reply_to | kernels | imagem f32 LE
  servidor -> 1 byte de ack (igual à caixa de entrada do sys)
  servidor -> conexão nova em reply_to: [u32 BE tamanho] + quadro WOF2 com a saída f32 LE
O modelo inteiro roda no ONNX Runtime (session.run). Uma requisição por vez, como o grupo.

NÃO rodar junto com o sys (mesma porta). Handler e client continuam os de sempre.

Uso (de resnet/ort_server/):
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  /root/venv_ortwebgpu/bin/python3 ort_server.py --ep webgpu [--porta 18080] [--csv ort_server_req.csv]

Grava uma linha por requisição em --csv (tempos em µs desde a época):
  req,model,bytes_in,t_conn,t_read,t_dec,t_run0,t_run1,t_end
  (passos do modelo equivalentes = t_run1 - t_dec; grupo inteiro = t_end - t_conn)
"""
import argparse, os, socket, struct, time
import numpy as np
import onnxruntime as ort

AQUI = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(AQUI, "..", "test_onnx")
# model_id (8 bits baixos) -> .onnx original. Fundidos e não fundidos usam o mesmo ONNX.
MODELOS = {
    1: "resnet50-v1-7.onnx", 8: "resnet50-v1-7.onnx", 11: "resnet50-v1-7.onnx",
    2: "vgg16-bn-7.onnx", 9: "vgg16-bn-7.onnx",
    3: "yolo26n.onnx", 12: "yolo26n.onnx", 14: "yolo26n.onnx",
    4: "resnet18-v1-7.onnx", 6: "resnet18-v1-7.onnx", 10: "resnet18-v1-7.onnx",
    5: "resnet34-v1-7.onnx", 7: "resnet34-v1-7.onnx", 13: "resnet34-v1-7.onnx",
}
EPS = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider", "webgpu": "WebGpuExecutionProvider"}
HDR = 24


def now_us():
    return time.time_ns() // 1000


def ler(s, n):
    b = bytearray(n)
    v = memoryview(b)
    i = 0
    while i < n:
        k = s.recv_into(v[i:], n - i)
        if k == 0:
            raise ConnectionError("conexão fechada no meio do quadro")
        i += k
    return b


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ep", default="webgpu", choices=EPS)
    a.add_argument("--porta", type=int, default=18080)
    a.add_argument("--ip", default="0.0.0.0")
    a.add_argument("--threads", type=int, default=0, help="CPU: 0 = padrão do ORT")
    a.add_argument("--vendor", type=int, default=0, help="WebGPU: vendor_id da placa (0 = a primeira que o VK_ICD_FILENAMES deixar)")
    a.add_argument("--modelos", default="10,11,9,12", help="model_ids carregados na subida")
    a.add_argument("--csv", default="ort_server_req.csv")
    o = a.parse_args()

    so = ort.SessionOptions()
    if o.threads:
        so.intra_op_num_threads = o.threads
        so.inter_op_num_threads = 1
    provs = [EPS[o.ep]]
    if o.ep == "webgpu":
        import onnxruntime_ep_webgpu as webgpu_ep
        ort.register_execution_provider_library("webgpu", webgpu_ep.get_library_path())
        devs = [d for d in ort.get_ep_devices() if d.ep_name == EPS["webgpu"]]
        if o.vendor:
            devs = [d for d in devs if d.device.vendor_id == o.vendor]
        if not devs:
            raise SystemExit("nenhum dispositivo WebGPU (confira VK_ICD_FILENAMES / --vendor)")
        d = devs[0]
        print(f"[ORT] WebGPU em vendor={d.device.vendor_id} device={d.device.device_id}")
        so.add_provider_for_devices([d], {})
        provs = None
    elif EPS[o.ep] not in ort.get_available_providers():
        raise SystemExit(f"{EPS[o.ep]} não disponível: {ort.get_available_providers()}")

    sess = {}
    for mid in [int(x) for x in o.modelos.split(",") if x]:
        arq = MODELOS[mid]
        s = ort.InferenceSession(os.path.join(ONNX, arq), so, providers=provs) if provs else ort.InferenceSession(os.path.join(ONNX, arq), so)
        inp = s.get_inputs()[0]
        shape = [x if isinstance(x, int) else 1 for x in inp.shape]
        s.run(None, {inp.name: np.zeros(shape, np.float32)})  # prepara (fora da medição)
        sess[mid] = (s, inp.name, shape)
        print(f"[ORT] modelo {mid} = {arq} {shape} ep={s.get_providers()[0]}")
    print(f"[ORT] ORT {ort.__version__} ep={o.ep}; ouvindo em {o.ip}:{o.porta} (NÃO rodar o sys junto)")

    novo = not os.path.exists(o.csv)
    log = open(o.csv, "a", buffering=1)
    if novo:
        log.write("req,model,bytes_in,t_conn,t_read,t_dec,t_run0,t_run1,t_end\n")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((o.ip, o.porta))
    srv.listen(64)
    while True:
        c, _ = srv.accept()
        t_conn = now_us()
        try:
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            n = struct.unpack(">I", ler(c, 4))[0]
            buf = ler(c, n)
            c.sendall(b"\x01")  # ack, como a caixa de entrada do sys
        finally:
            c.close()
        t_read = now_us()
        if bytes(buf[0:4]) != b"WOF2":
            print("[ERRO] quadro sem WOF2; descartado")
            continue
        req, mid_raw, passo, origem = struct.unpack_from("<IIII", buf, 4)
        rl, kl = struct.unpack_from("<HH", buf, 20)
        reply_to = bytes(buf[HDR:HDR + rl]).decode()
        mid = mid_raw & 0xFF
        if mid not in sess:
            print(f"[ERRO] model_id {mid} não carregado (--modelos); requisição {req} descartada")
            continue
        s, nome, shape = sess[mid]
        x = np.frombuffer(buf, dtype="<f4", offset=HDR + rl + kl).reshape(shape)
        t_dec = now_us()
        t_run0 = now_us()
        y = s.run(None, {nome: x})[0]
        t_run1 = now_us()
        out = np.ascontiguousarray(y, dtype="<f4").tobytes()
        corpo = b"WOF2" + struct.pack("<IIIIHH", req, mid_raw, passo, 0, 0, 0) + out
        host, porta = reply_to.rsplit(":", 1)
        r = socket.create_connection((host, int(porta)))
        r.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        r.sendall(struct.pack(">I", len(corpo)) + corpo)
        r.close()
        t_end = now_us()
        log.write(f"{req},{mid},{n + 4},{t_conn},{t_read},{t_dec},{t_run0},{t_run1},{t_end}\n")


if __name__ == "__main__":
    main()
