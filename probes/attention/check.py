import numpy as np,sys,os,subprocess
T,R,root,batch,ctx=sys.argv[1:6]; B=int(batch); C=int(ctx); W=576; H=16
D=f'{root}/c{B}_{C}'; os.makedirs(D,exist_ok=True); g=np.random.default_rng(B*7+C)
def b16(x):
    b=np.asarray(x,np.float32).view(np.uint32).astype(np.uint64); return ((b+0x7fff+((b>>16)&1))>>16).astype(np.uint16)
def f(h): return (h.astype(np.uint32)<<16).view(np.float32)
q=b16(g.normal(0,1.6,(B,H,W))); kv=b16(g.normal(0,1,(C,W)))
vis=np.ones((B,C),bool); 
for r in range(B): vis[r,C-B+r+1:]=False; vis[r,g.integers(0,C,C//10)]=False
mask=np.where(vis,0,-1e30).astype(np.float32); sink=g.normal(1,2,H).astype(np.float32)
q.tofile(D+'/in_q.bin'); kv.tofile(D+'/in_cache.bin'); mask.tofile(D+'/in_mask.bin'); np.repeat(sink,B).astype(np.float32).tofile(D+'/in_sink.bin'); np.array([1/24],np.float32).tofile(D+'/in_scale.bin')
subprocess.run([T,'build',root+'/attn.axk',D+'/k.axmodel','-D',f'batch={B}','-D',f'context={C}'],check=True); subprocess.run([R,D+'/k.axmodel',D],check=True)
Q=f(q).astype(float); K=f(kv).astype(float)
s=np.einsum('bhw,cw->bhc',Q,K)/24; s=np.where(vis[:,None,:],s,-np.inf); m=np.maximum(s.max(2),sink[None,:]); p=np.exp(s-m[...,None]); p/= (p.sum(2)+np.exp(sink[None,:]-m))[...,None]
want=np.einsum('bhc,cw->bhw',p,K); got=f(np.fromfile(D+'/sim_out.bin',np.uint16)).reshape(B,H,W).astype(float)
e=got-want; print(B,C,'max abs err',abs(e).max(),'relative rms',np.sqrt((e**2).mean()/(want**2).mean()),'nan',np.isnan(got).sum(),'peak share',p.max(2).mean())
