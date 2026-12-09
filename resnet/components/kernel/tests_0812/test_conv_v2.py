# Testa os caminhos do conv_v2.wgsl contra numpy (llvmpipe via wgpu-py).
import wgpu, numpy as np, sys
src=open(sys.argv[1]).read()
dev=wgpu.gpu.request_adapter_sync(power_preference="high-performance").request_device_sync()
mod=dev.create_shader_module(code=src)
U=wgpu.BufferUsage; S=wgpu.ShaderStage.COMPUTE
ents=[{"binding":0,"visibility":S,"buffer":{"type":"uniform"}}]
for b,t in [(1,"read-only-storage"),(2,"read-only-storage"),(3,"read-only-storage"),(4,"read-only-storage"),(5,"storage"),(6,"storage"),(7,"storage")]:
    ents.append({"binding":b,"visibility":S,"buffer":{"type":t}})
bgl=dev.create_bind_group_layout(entries=ents); pl=dev.create_pipeline_layout(bind_group_layouts=[bgl])
P={e:dev.create_compute_pipeline(layout=pl,compute={"module":mod,"entry_point":e}) for e in ["main","main_split","split_reduce","wino_wt","wino_in","wino_gemm","wino_out","direct"]}
def sbuf(a,rw=False): return dev.create_buffer_with_data(data=np.asarray(a,np.float32),usage=U.STORAGE|U.COPY_SRC|U.COPY_DST)
def ebuf(n): return dev.create_buffer(size=max(n,4)*4,usage=U.STORAGE|U.COPY_SRC)
def ref(x,w,a,b,cin,h,wd,cout,kh,kw,s,p,g,act):
    oh=(h+2*p-kh)//s+1; ow=(wd+2*p-kw)//s+1
    xp=np.pad(x.reshape(cin,h,wd).astype(np.float64),((0,0),(p,p),(p,p)))
    W=w.reshape(cout,cin//g,kh,kw); o=np.zeros((cout,oh,ow)); cpg=cin//g; opg=cout//g
    for co in range(cout):
        gi=co//opg
        for ki in range(kh):
            for kj in range(kw):
                o[co]+=np.tensordot(W[co,:,ki,kj],xp[gi*cpg:(gi+1)*cpg,ki:ki+s*oh:s,kj:kj+s*ow:s],1)
    v=o*a[:,None,None]+b[:,None,None]
    if act==1: v=np.maximum(v,0)
    if act==2: v=v/(1+np.exp(-v))
    return v.ravel()
def grid1(n):
    wg=(n+255)//256; gx=min(wg,65535); return (gx,(wg+gx-1)//gx,1)
def run(path,x,w,a,b,cin,h,wd,cout,kh,kw,s,p,g,act,ksplit=1):
    oh=(h+2*p-kh)//s+1; ow=(wd+2*p-kw)//s+1; N=oh*ow; cpg=cout//g; K=(cin//g)*kh*kw; nt=(K+15)//16
    ktper=(nt+ksplit-1)//ksplit; ksplit=(nt+ktper-1)//ktper
    th=(oh+1)//2; tw=(ow+1)//2; Pt=th*tw
    pr=np.array([cout,cin,h,wd,kh,kw,s,p,oh,ow,g,act,ksplit,ktper,th,tw],np.uint32)
    ub=dev.create_buffer_with_data(data=pr,usage=U.UNIFORM)
    bx,bw,ba,bb=sbuf(x),sbuf(w),sbuf(a),sbuf(b); out=ebuf(cout*N)
    if path=="split": s6,s7=ebuf(ksplit*cout*N),ebuf(1)
    elif path=="wino": s6,s7=ebuf(16*cin*Pt),ebuf(16*cout*max(cin,Pt))
    else: s6,s7=ebuf(1),ebuf(1)
    def bg(b2,b6,b7): return dev.create_bind_group(layout=bgl,entries=[{"binding":i,"resource":{"buffer":q}} for i,q in enumerate([ub,bx,b2,ba,bb,out,b6,b7])])
    enc=dev.create_command_encoder(); cp=enc.begin_compute_pass()
    def d(e,grp,gr): cp.set_pipeline(P[e]); cp.set_bind_group(0,grp); cp.dispatch_workgroups(*gr)
    if path=="main": d("main",bg(bw,s6,s7),((N+63)//64,(cpg+63)//64,g))
    elif path=="direct": d("direct",bg(bw,s6,s7),((ow+7)//8,(oh+7)//8,(cout+3)//4))
    elif path=="split":
        grp=bg(bw,s6,s7); d("main_split",grp,((N+63)//64,(cpg+63)//64,g*ksplit)); d("split_reduce",grp,grid1(cout*N))
    elif path=="wino":
        Ub=ebuf(16*cout*cin); Mb=ebuf(16*cout*Pt)
        d("wino_wt",bg(bw,s6,Ub),grid1(cout*cin))
        d("wino_in",bg(bw,s6,Mb),grid1(cin*Pt))
        d("wino_gemm",bg(Ub,s6,Mb),((Pt+63)//64,(cout+63)//64,16))
        d("wino_out",bg(bw,s6,Mb),grid1(cout*Pt))
    cp.end(); dev.queue.submit([enc.finish()])
    return np.frombuffer(dev.queue.read_buffer(out),np.float32)
rng=np.random.default_rng(0); bad=0
cases=[(3,32,32,64,7,7,2,3,1),(64,14,14,64,3,3,1,1,1),(64,9,11,128,1,1,2,0,1),(32,13,13,48,3,3,2,1,1),
 (17,7,7,70,3,3,1,1,1),(32,10,10,32,3,3,1,1,32),(64,8,8,128,3,3,1,1,2),(256,7,7,512,1,1,1,0,1),(3,20,20,16,3,3,2,1,1),
 (128,7,7,96,3,3,1,1,1),(40,15,17,72,3,3,1,1,1),(16,9,9,24,3,3,1,0,1)]
for c in cases:
    cin,h,wd,cout,kh,kw,s,p,g=c
    x=rng.standard_normal(cin*h*wd); w=rng.standard_normal(cout*(cin//g)*kh*kw)*0.1
    a=rng.standard_normal(cout); b=rng.standard_normal(cout)
    paths=["main","direct","split"]
    if kh==3 and kw==3 and s==1 and g==1: paths.append("wino")
    for act in (0,1,2):
        r=ref(x,w,a,b,*c,act)
        for pth in paths:
            for ks in ([1] if pth!="split" else [2,3,7]):
                o=run(pth,x,w,a,b,*c,act,ksplit=ks); err=np.max(np.abs(o-r))/(np.max(np.abs(r))+1e-9)
                ok=err<(5e-4 if pth=="wino" else 1e-4); bad+=not ok
                if not ok or act==2: print(c,act,pth,ks,"rel_err=%.2e"%err,"OK" if ok else "FAIL")
print("FALHAS:",bad)
