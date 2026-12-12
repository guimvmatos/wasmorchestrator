import numpy as np, wgpu, sys
d = wgpu.gpu.request_adapter_sync().request_device_sync()
SH = d.create_shader_module(code=open(sys.argv[1] if len(sys.argv) > 1 else 'conv.wgsl').read())
U = wgpu.BufferUsage
def buf(a): return d.create_buffer_with_data(data=np.ascontiguousarray(a, np.float32), usage=U.STORAGE | U.COPY_SRC)
def obuf(n): return d.create_buffer(size=max(4, n * 4), usage=U.STORAGE | U.COPY_SRC)
BT = wgpu.BufferBindingType
BGL = d.create_bind_group_layout(entries=[{'binding': i, 'visibility': wgpu.ShaderStage.COMPUTE, 'buffer': {'type': t}} for i, t in enumerate([BT.uniform] + [BT.read_only_storage] * 4 + [BT.storage] * 3)])
PL = d.create_pipeline_layout(bind_group_layouts=[BGL])
pls = {}
def pl(e):
    if e not in pls:
        pls[e] = d.create_compute_pipeline(layout=PL, compute={'module': SH, 'entry_point': e})
    return pls[e]
def run(e, bufs, grid):
    p = pl(e)
    lay = BGL
    # 'auto' layout only includes used bindings
    ents = []
    for i, b in enumerate(bufs):
        ents.append({'binding': i, 'resource': {'buffer': b}})
    try:
        bg = d.create_bind_group(layout=lay, entries=ents)
    except Exception:
        used = [x for x in ents]  # fallback
        raise
    enc = d.create_command_encoder(); c = enc.begin_compute_pass(); c.set_pipeline(p); c.set_bind_group(0, bg); c.dispatch_workgroups(*grid); c.end()
    d.queue.submit([enc.finish()])
def cg(n):
    gx = min((n + 255) // 256, 65535); return (gx, ((n + 255) // 256 + gx - 1) // gx, 1)
def ref(x, w, a, b, pad, act):
    ci, h, wd = x.shape; co = w.shape[0]
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad))).astype(np.float64)
    oh, ow = h + 2 * pad - 2, wd + 2 * pad - 2
    o = np.zeros((co, oh, ow))
    for ki in range(3):
        for kj in range(3):
            o += np.einsum('oc,chw->ohw', w[:, :, ki, kj].astype(np.float64), xp[:, ki:ki + oh, kj:kj + ow])
    o = o * a[:, None, None] + b[:, None, None]
    if act == 1: o = np.maximum(o, 0)
    if act == 2: o = o / (1 + np.exp(-o))
    return o
fails = 0; worst = 0
rng = np.random.default_rng(1)
for (cin, cout, h, wd, pad) in [(16, 16, 8, 8, 1), (64, 64, 56, 56, 1), (32, 48, 13, 17, 1), (128, 128, 28, 28, 1), (64, 32, 14, 14, 1), (24, 40, 9, 7, 0), (512, 512, 14, 14, 1), (3, 64, 20, 20, 1)]:
    for act in (0, 1, 2):
        x = rng.standard_normal((cin, h, wd)).astype(np.float32)
        w = (rng.standard_normal((cout, cin, 3, 3)) / np.sqrt(cin * 9)).astype(np.float32)
        a = rng.uniform(0.5, 1.5, cout).astype(np.float32); bb = rng.standard_normal(cout).astype(np.float32)
        oh, ow = h + 2 * pad - 2, wd + 2 * pad - 2
        th, tw = (oh + 3) // 4, (ow + 3) // 4; P = th * tw
        prm = np.array([cout, cin, h, wd, 3, 3, 1, pad, oh, ow, 1, act, 1, 1, th, tw], np.uint32)
        pr = d.create_buffer_with_data(data=prm, usage=U.UNIFORM)
        bx, bw, ba, bbb = buf(x), buf(w), buf(a), buf(bb)
        out = obuf(cout * oh * ow); Ub = obuf(36 * cout * cin); V = obuf(36 * cin * P); M = obuf(36 * cout * P); dm = obuf(1)
        run('wino4_wt', [pr, bx, bw, ba, bbb, out, dm, Ub], cg(cout * cin))
        run('wino4_in', [pr, bx, bw, ba, bbb, out, V, M], cg(cin * P))
        run('wino_gemm', [pr, bx, Ub, ba, bbb, out, V, M], ((P + 63) // 64, (cout + 63) // 64, 36))
        run('wino4_out', [pr, bx, bw, ba, bbb, out, V, M], cg(cout * P))
        y = np.frombuffer(d.queue.read_buffer(out), np.float32).reshape(cout, oh, ow)
        r = ref(x, w, a, bb, pad, act)
        err = np.abs(y - r).max() / (np.abs(r).max() + 1e-9)
        worst = max(worst, err)
        ok = err < 1e-4
        fails += not ok
        print(f'cin={cin:3d} cout={cout:3d} {h}x{wd} pad={pad} act={act}: erro rel máx {err:.2e} {"ok" if ok else "FALHA"}')
print(f'falhas: {fails}; pior erro relativo {worst:.2e}')
