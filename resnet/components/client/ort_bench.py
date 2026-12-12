#!/usr/bin/env python3
"""10/12: tempo do ONNX Runtime nativo (referência) nos mesmos modelos e entradas.
Uso: python3 ort_bench.py --ep cpu|cuda|webgpu [--threads N] [--warmup 3] [--reps 30] [--csv X.csv] [--label Y]
Roda R18, R50, VGG16-BN e YOLO26n (os .onnx originais de test_onnx/) com input_image2.bin / input_image.bin.
Imprime mediana/p95 e o top-1 (classificadores), igual à saída do client.
"""
import argparse, csv, os, time
import numpy as np
import onnxruntime as ort

AQUI = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(AQUI, "..", "..", "test_onnx")
MODELOS = [("r18", "resnet18-v1-7.onnx", "input_image2.bin"),
           ("r50", "resnet50-v1-7.onnx", "input_image2.bin"),
           ("vgg", "vgg16-bn-7.onnx", "input_image2.bin"),
           ("yolo", "yolo26n.onnx", "input_image.bin")]
EPS = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider", "webgpu": "WebGpuExecutionProvider"}

a = argparse.ArgumentParser()
a.add_argument("--ep", default="cpu", choices=EPS)
a.add_argument("--threads", type=int, default=0, help="0 = padrão do ORT (todos os núcleos físicos)")
a.add_argument("--warmup", type=int, default=3)
a.add_argument("--reps", type=int, default=30)
a.add_argument("--csv", default="")
a.add_argument("--label", default="")
a.add_argument("--so", default="", help="modelos separados por vírgula (r18,r50,vgg,yolo)")
o = a.parse_args()

prov = EPS[o.ep]
so = ort.SessionOptions()
provs = [prov]
if o.ep == "webgpu":
    # plugin EP (pip onnxruntime-ep-webgpu, ORT >= 1.24.4; Dawn -> Vulkan). A placa é
    # escolhida com VK_ICD_FILENAMES, como no nosso runtime.
    import onnxruntime_ep_webgpu as webgpu_ep
    ort.register_execution_provider_library("webgpu", webgpu_ep.get_library_path())
    devs = [d for d in ort.get_ep_devices() if d.ep_name == prov]
    if not devs:
        raise SystemExit(f"nenhum dispositivo WebGPU: {[d.ep_name for d in ort.get_ep_devices()]}")
    print("WebGPU:", [(d.device.vendor_id, d.device.device_id, dict(d.ep_metadata)) for d in devs])
    so.add_provider_for_devices(devs[:1], {})
    provs = None
elif prov not in ort.get_available_providers():
    raise SystemExit(f"{prov} não disponível neste onnxruntime ({ort.__version__}): {ort.get_available_providers()}")
if o.threads:
    so.intra_op_num_threads = o.threads
    so.inter_op_num_threads = 1
print(f"ORT {ort.__version__} ep={o.ep} threads={o.threads or 'padrão'}")

linhas = []
for nome, arq, ent in MODELOS:
    if o.so and nome not in o.so.split(","):
        continue
    s = ort.InferenceSession(os.path.join(ONNX, arq), so, providers=provs) if provs else ort.InferenceSession(os.path.join(ONNX, arq), so)
    ativo = s.get_providers()[0]
    inp = s.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    x = np.fromfile(os.path.join(AQUI, ent), dtype=np.float32).reshape(shape)
    for _ in range(o.warmup):
        y = s.run(None, {inp.name: x})
    t = []
    for _ in range(o.reps):
        t0 = time.perf_counter()
        y = s.run(None, {inp.name: x})
        t.append((time.perf_counter() - t0) * 1000.0)
    t = np.array(t)
    top1 = int(np.argmax(y[0].reshape(-1))) if nome != "yolo" else -1
    print(f"{nome}: mediana {np.median(t):.3f} ms | média {t.mean():.3f} ms | p95 {np.percentile(t, 95):.3f} ms | p99 {np.percentile(t, 99):.3f} ms | mín {t.min():.3f} | máx {t.max():.3f}"
          f" | top1 {top1 if top1 >= 0 else '-'} | ep ativo {ativo}")
    for i, v in enumerate(t):
        linhas.append([o.label, nome, o.ep, o.threads, i, f"{v:.4f}", top1])
if o.csv:
    novo = not os.path.exists(o.csv)
    with open(o.csv, "a", newline="") as f:
        w = csv.writer(f)
        if novo:
            w.writerow(["label", "modelo", "ep", "threads", "rep", "ms", "top1"])
        w.writerows(linhas)
