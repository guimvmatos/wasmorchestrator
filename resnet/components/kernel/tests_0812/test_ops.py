# Testa os shaders com WG = 64/128/256 contra numpy (llvmpipe via wgpu-py).
import wgpu, numpy as np, sys, os
D=sys.argv[1]
dev=wgpu.gpu.request_adapter_sync().request_device_sync(); U=wgpu.BufferUsage
def code(f): return open(os.path.join(D,f)).read()
def pl(f,entry="main",wg=None):
    comp={"module":dev.create_shader_module(code=code(f)),"entry_point":entry}
    if wg: comp["constants"]={"WG":wg}
    return dev.create_compute_pipeline(layout="auto",compute=comp)
def sb(a,u=False):
    a=np.asarray(a); return dev.create_buffer_with_data(data=a,usage=(U.UNIFORM if u else U.STORAGE)|U.COPY_SRC)
def eb(n): return dev.create_buffer(size=max(n,1)*4,usage=U.STORAGE|U.COPY_SRC)
def go(steps):
    e=dev.create_command_encoder(); c=e.begin_compute_pass()
    for p,bufs,g in steps:
        bg=dev.create_bind_group(layout=p.get_bind_group_layout(0),entries=[{"binding":i,"resource":{"buffer":b}} for i,b in enumerate(bufs)])
        c.set_pipeline(p); c.set_bind_group(0,bg); c.dispatch_workgroups(*g)
    c.end(); dev.queue.submit([e.finish()])
def rd(b): return np.frombuffer(dev.queue.read_buffer(b),np.float32)
def g1(n,wg): w=(n+wg-1)//wg; gx=min(w,65535); return (gx,(w+gx-1)//gx,1)
rng=np.random.default_rng(3); bad=0
def chk(name,o,r,tol=1e-5):
    global bad; e=np.max(np.abs(o-r))/(np.max(np.abs(r))+1e-9); ok=e<tol; bad+=not ok; print(f"{name:28s} {e:.1e} {'OK' if ok else 'FAIL'}")
for wg in (64,128,256):
    n=70001; x=rng.standard_normal(n).astype(np.float32); y=rng.standard_normal(97).astype(np.float32)
    for op,ref in [(0,1/(1+np.exp(-x))),(1,x/(1+np.exp(-x))),(2,np.maximum(x,0))]:
        o=eb(n); go([(pl("unary.wgsl",wg=wg),[sb(np.array([n,op],np.uint32)),sb(x),o],g1(n,wg))]); chk(f"unary op{op} WG{wg}",rd(o),ref)
    yb=np.resize(y,n)
    for op,ref in [(0,x+yb),(1,x-yb),(2,x*yb),(4,np.maximum(x+yb,0))]:
        o=eb(n); go([(pl("binop.wgsl",wg=wg),[sb(np.array([n,97,op],np.uint32)),sb(x),sb(y),o],g1(n,wg))]); chk(f"binop op{op} WG{wg}",rd(o),ref)
    C,H,W=37,13,11; t=rng.standard_normal(C*H*W).astype(np.float32); a=rng.standard_normal(C).astype(np.float32); b=rng.standard_normal(C).astype(np.float32)
    o=eb(C*H*W); go([(pl("bn.wgsl",wg=wg),[sb(np.array([C*H*W,H*W,0,0],np.uint32),True),sb(t),sb(a),sb(b),o],g1(C*H*W,wg))])
    chk(f"bn WG{wg}",rd(o),(t.reshape(C,-1)*a[:,None]+b[:,None]).ravel())
    k,s,p=3,2,1; oh=(H+2*p-k)//s+1; ow=(W+2*p-k)//s+1
    o=eb(C*oh*ow); go([(pl("maxpool.wgsl",wg=wg),[sb(np.array([C,H,W,k,k,s,p,oh,ow,0,0,0],np.uint32),True),sb(t),o],g1(C*oh*ow,wg))])
    tp=np.pad(t.reshape(C,H,W),((0,0),(p,p),(p,p)),constant_values=-np.inf); ref=np.full((C,oh,ow),-np.inf)
    for i in range(k):
        for j in range(k): ref=np.maximum(ref,tp[:,i:i+s*oh:s,j:j+s*ow:s])
    chk(f"maxpool WG{wg}",rd(o),ref.ravel())
    o=eb(C); go([(pl("gap.wgsl",wg=wg),[sb(np.array([C,H*W,0,0],np.uint32),True),sb(t),o],(C,1,1))]); chk(f"gap WG{wg}",rd(o),t.reshape(C,-1).mean(1))
    fi,fo=300,77; xv=rng.standard_normal(fi).astype(np.float32); Wm=rng.standard_normal((fo,fi)).astype(np.float32); bv=rng.standard_normal(fo).astype(np.float32)
    o=eb(fo); go([(pl("gemm.wgsl",wg=wg),[sb(np.array([fi,fo,0,0],np.uint32),True),sb(xv),sb(Wm.ravel()),sb(bv),o],(fo,1,1))]); chk(f"gemm WG{wg}",rd(o),Wm@xv+bv)
# matmul com e sem split
for M,K,N,B,ks in [(17,200,9,2,1),(17,200,9,2,3),(5,64,40,1,4),(64,64,64,1,1)]:
    L=rng.standard_normal((B,M,K)).astype(np.float32); R=rng.standard_normal((B,K,N)).astype(np.float32)
    nt=(K+15)//16; kt=(nt+ks-1)//ks; ks=(nt+kt-1)//kt
    P=sb(np.array([M,K,N,B,ks,kt],np.uint32)); offs=sb(np.array(sum([[b*M*K,b*K*N] for b in range(B)],[]),np.uint32)); o=eb(B*M*N)
    if ks==1: go([(pl("matmul.wgsl"),[P,offs,sb(L),sb(R),o],((N+15)//16,(M+15)//16,B))])
    else:
        part=eb(ks*B*M*N); go([(pl("matmul.wgsl","main_split"),[P,offs,sb(L),sb(R),part],((N+15)//16,(M+15)//16,B*ks)),(pl("matmul_reduce.wgsl",wg=128),[P,part,o],g1(B*M*N,128))])
    chk(f"matmul {M}x{K}x{N} b{B} ks{ks}",rd(o),(L.astype(np.float64)@R).ravel(),1e-5)
print("FALHAS:",bad)
