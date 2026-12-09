import wgpu, numpy as np, sys
dev=wgpu.gpu.request_adapter_sync().request_device_sync(); U=wgpu.BufferUsage
pl=dev.create_compute_pipeline(layout="auto",compute={"module":dev.create_shader_module(code=open(sys.argv[1]).read()),"entry_point":"main"})
rng=np.random.default_rng(2); bad=0
for M,K,N,B in [(1,1,1,1),(17,33,9,2),(64,64,64,1),(400,32,400,2),(5,100,3,3)]:
    L=rng.standard_normal((B,M,K)).astype(np.float32); R=rng.standard_normal((B,K,N)).astype(np.float32)
    offs=np.array(sum([[b*M*K,b*K*N] for b in range(B)],[]),np.uint32)
    bufs=[dev.create_buffer_with_data(data=a,usage=U.STORAGE) for a in (np.array([M,K,N,B],np.uint32),offs,L.ravel(),R.ravel())]
    out=dev.create_buffer(size=B*M*N*4,usage=U.STORAGE|U.COPY_SRC); bufs.append(out)
    bg=dev.create_bind_group(layout=pl.get_bind_group_layout(0),entries=[{"binding":i,"resource":{"buffer":q}} for i,q in enumerate(bufs)])
    e=dev.create_command_encoder(); c=e.begin_compute_pass(); c.set_pipeline(pl); c.set_bind_group(0,bg); c.dispatch_workgroups((N+15)//16,(M+15)//16,B); c.end(); dev.queue.submit([e.finish()])
    o=np.frombuffer(dev.queue.read_buffer(out),np.float32); r=(L.astype(np.float64)@R).ravel()
    err=np.max(np.abs(o-r))/np.max(np.abs(r)); print(M,K,N,B,"%.2e"%err); bad+=err>1e-5
print("FALHAS:",bad)
