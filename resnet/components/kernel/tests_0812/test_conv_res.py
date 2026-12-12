# 11/12: testa o conv.wgsl com o binding 8 (resíduo): todos os caminhos, act 0..3, contra numpy.
import numpy as np, wgpu, sys
d = wgpu.gpu.request_adapter_sync().request_device_sync()
SH = d.create_shader_module(code=open(sys.argv[1] if len(sys.argv) > 1 else 'conv.wgsl').read())
U = wgpu.BufferUsage; BT = wgpu.BufferBindingType
BGL = d.create_bind_group_layout(entries=[{'binding': i, 'visibility': wgpu.ShaderStage.COMPUTE, 'buffer': {'type': t}} for i, t in enumerate([BT.uniform] + [BT.read_only_storage] * 4 + [BT.storage] * 3 + [BT.read_only_storage])])
PL = d.create_pipeline_layout(bind_group_layouts=[BGL])
pls = {}
def pl(e):
    if e not in pls: pls[e] = d.create_compute_pipeline(layout=PL, compute={'module': SH, 'entry_point': e})
    return pls[e]
def buf(a): return d.create_buffer_with_data(data=np.ascontiguousarray(a, np.float32), usage=U.STORAGE | U.COPY_SRC)
def obuf(n): return d.create_buffer(size=max(4, n * 4), usage=U.STORAGE | U.COPY_SRC)
def run(e, bufs, grid):
    bg = d.create_bind_group(layout=BGL, entries=[{'binding': i, 'resource': {'buffer': b}} for i, b in enumerate(bufs)])
    enc = d.create_command_encoder(); c = enc.begin_compute_pass(); c.set_pipeline(pl(e)); c.set_bind_group(0, bg); c.dispatch_workgroups(*grid); c.end(); d.queue.submit([enc.finish()])
def cg(n):
    gx = min((n + 255) // 256, 65535); return (gx, ((n + 255) // 256 + gx - 1) // gx, 1)
def ref(x, w, a, b, k, s, pad, g, act, res):
    ci, h, wd = x.shape; co = w.shape[0]; cpg = ci // g; opg = co // g
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad))).astype(np.float64)
    oh = (h + 2 * pad - k) // s + 1; ow = (wd + 2 * pad - k) // s + 1
    o = np.zeros((co, oh, ow))
    for gi in range(g):
        for ki in range(k):
            for kj in range(k):
                o[gi*opg:(gi+1)*opg] += np.einsum('oc,chw->ohw', w[gi*opg:(gi+1)*opg, :, ki, kj].astype(np.float64), xp[gi*cpg:(gi+1)*cpg, ki:ki + s*oh:s, kj:kj + s*ow:s])
    o = o * a[:, None, None] + b[:, None, None]
    if act == 1: o = np.maximum(o, 0)
    if act in (2, 3): o = o / (1 + np.exp(-o))
    if act == 3: o = o + res.reshape(o.shape)
    return o
rng = np.random.default_rng(2); fails = 0; worst = 0
cases = [  # (cin, cout, h, w, k, s, pad, g, caminho)
    (64, 64, 56, 56, 3, 1, 1, 1, 'w4'), (64, 64, 14, 14, 3, 1, 1, 1, 'w2'), (32, 48, 20, 20, 1, 1, 0, 1, 'main'),
    (256, 64, 7, 7, 3, 1, 1, 1, 'split'), (16, 16, 20, 20, 3, 1, 1, 16, 'direct'), (32, 16, 40, 40, 3, 1, 1, 1, 'main'), (16, 32, 13, 11, 3, 2, 1, 1, 'main')]
for (cin, cout, h, wd, k, s, pad, g, path) in cases:
    for act in (0, 1, 2, 3):
        x = rng.standard_normal((cin, h, wd)).astype(np.float32)
        w = (rng.standard_normal((cout, cin // g, k, k)) / np.sqrt(cin // g * k * k)).astype(np.float32)
        a = rng.uniform(0.5, 1.5, cout).astype(np.float32); b = rng.standard_normal(cout).astype(np.float32)
        oh = (h + 2 * pad - k) // s + 1; ow = (wd + 2 * pad - k) // s + 1; N = oh * ow
        res = rng.standard_normal(cout * N).astype(np.float32)
        bx, bw, ba, bb, br = buf(x), buf(w), buf(a), buf(b), buf(res) if act == 3 else obuf(1)
        out = obuf(cout * N); dm = obuf(1)
        if path in ('w2', 'w4'):
            t = 4 if path == 'w4' else 2; ne = 36 if path == 'w4' else 16; pre = 'wino4_' if path == 'w4' else 'wino_'
            th, tw = (oh + t - 1) // t, (ow + t - 1) // t; P = th * tw
            pr = d.create_buffer_with_data(data=np.array([cout, cin, h, wd, k, k, s, pad, oh, ow, g, act, 1, 1, th, tw], np.uint32), usage=U.UNIFORM)
            Ub = obuf(ne * cout * cin); V = obuf(ne * cin * P); M = obuf(ne * cout * P)
            run(pre + 'wt', [pr, bx, bw, ba, bb, out, V, Ub, br], cg(cout * cin))
            run(pre + 'in', [pr, bx, bw, ba, bb, out, V, M, br], cg(cin * P))
            run('wino_gemm', [pr, bx, Ub, ba, bb, out, V, M, br], ((P + 63) // 64, (cout + 63) // 64, ne))
            run(pre + 'out', [pr, bx, bw, ba, bb, out, V, M, br], cg(cout * P))
        elif path == 'split':
            K = cin * k * k; nt = (K + 15) // 16; ks = 4; ktper = (nt + ks - 1) // ks; ks = (nt + ktper - 1) // ktper
            pr = d.create_buffer_with_data(data=np.array([cout, cin, h, wd, k, k, s, pad, oh, ow, g, act, ks, ktper, 0, 0], np.uint32), usage=U.UNIFORM)
            sc = obuf(ks * cout * N)
            run('main_split', [pr, bx, bw, ba, bb, out, sc, dm, br], ((N + 63) // 64, (cout // g + 63) // 64, g * ks))
            run('split_reduce', [pr, bx, bw, ba, bb, out, sc, dm, br], cg(cout * N))
        else:
            pr = d.create_buffer_with_data(data=np.array([cout, cin, h, wd, k, k, s, pad, oh, ow, g, act, 1, 1, 0, 0], np.uint32), usage=U.UNIFORM)
            if path == 'direct':
                run('direct', [pr, bx, bw, ba, bb, out, dm, obuf(1), br], ((ow + 7) // 8, (oh + 7) // 8, (cout + 3) // 4))
            else:
                run('main', [pr, bx, bw, ba, bb, out, dm, obuf(1), br], ((N + 63) // 64, (cout // g + 63) // 64, g))
        y = np.frombuffer(d.queue.read_buffer(out), np.float32).reshape(cout, oh, ow)
        r = ref(x, w, a, b, k, s, pad, g, act, res)
        err = np.abs(y - r).max() / (np.abs(r).max() + 1e-9); worst = max(worst, err); ok = err < 1e-4; fails += not ok
        print(f'{path:6s} {cin}->{cout} {h}x{wd} k{k} s{s} g{g} act={act}: {err:.2e} {"ok" if ok else "FALHA"}')
print(f'falhas: {fails}; pior erro relativo {worst:.2e}')
