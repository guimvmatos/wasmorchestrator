import wgpu, numpy as np, sys
dev=wgpu.gpu.request_adapter_sync().request_device_sync()
pl=dev.create_compute_pipeline(layout="auto",compute={"module":dev.create_shader_module(code=open(sys.argv[1]).read()),"entry_point":"main"})
rng=np.random.default_rng(1); bad=0
for fin,fout in [(512,1000),(2048,1000),(300,7),(4096,100),(1,3)]:
    x=rng.standard_normal(fin).astype(np.float32); W=rng.standard_normal((fout,fin)).astype(np.float32); b=rng.standard_normal(fout).astype(np.float32)
    U=wgpu.BufferUsage
    bufs=[dev.create_buffer_with_data(data=np.array([fin,fout,0,0],np.uint32),usage=U.UNIFORM)]+[dev.create_buffer_with_data(data=a,usage=U.STORAGE) for a in (x,W.ravel(),b)]
    out=dev.create_buffer(size=fout*4,usage=U.STORAGE|U.COPY_SRC); bufs.append(out)
    bg=dev.create_bind_group(layout=pl.get_bind_group_layout(0),entries=[{"binding":i,"resource":{"buffer":q}} for i,q in enumerate(bufs)])
    e=dev.create_command_encoder(); c=e.begin_compute_pass(); c.set_pipeline(pl); c.set_bind_group(0,bg); c.dispatch_workgroups(min(fout,65535),1,1); c.end(); dev.queue.submit([e.finish()])
    o=np.frombuffer(dev.queue.read_buffer(out),np.float32); r=W.astype(np.float64)@x+b
    err=np.max(np.abs(o-r))/np.max(np.abs(r)); print(fin,fout,"%.2e"%err); bad+=err>1e-5
print("FALHAS:",bad)
