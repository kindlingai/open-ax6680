import numpy as np,sys,os,subprocess
T,R,root,batch,win,sel,name=sys.argv[1:8]; B,WN,SL=int(batch),int(win),int(sel); C=WN+SL; W=512; H=16; TOT=8192
D=f'{root}/{name}'; os.makedirs(D,exist_ok=True); g=np.random.default_rng(B*7+C)
def b16(x):
    b=np.asarray(x,np.float32).view(np.uint32).astype(np.uint64); return ((b+0x7fff+((b>>16)&1))>>16).astype(np.uint16)
def f(h): return (h.astype(np.uint32)<<16).view(np.float32)
q=b16(g.normal(0,1.6,(B,H,W))); rec=b16(g.normal(0,1,(max(WN,1),W))); old=b16(g.normal(0,1,(TOT,W))); order=g.choice(TOT,max(SL,8),replace=False).astype(np.int32)
rec[:WN-128]=0
kv=np.concatenate([rec[:WN],old[order[:SL]]])
vis=np.ones((B,C),bool)
for r in range(B): vis[r,WN-B+r+1:WN]=False; vis[r,g.integers(0,C,C//10)]=False
vis[:,:WN-128]=False
mask=np.where(vis,0,-1e30).astype(np.float32); sink=g.normal(1,2,H).astype(np.float32)
for n,v in (('q',q),('recent',rec),('older',old),('order',order),('mask',mask),('sink',np.repeat(sink,B).astype(np.float32)),('scale',np.array([512**-.5],np.float32))): v.tofile(f'{D}/in_{n}.bin')
subprocess.run([T,'build',root+'/attn.axk',D+'/k.axmodel','-D','width=512','-D',f'batch={B}','-D',f'window={WN}','-D',f'selected={SL}'],check=True); subprocess.run([R,D+'/k.axmodel',D],check=True)
Q=f(q).astype(float); K=f(kv).astype(float)
s=np.einsum('bhw,cw->bhc',Q,K)*np.float32(512**-.5); s=np.where(vis[:,None,:],s,-np.inf); m=np.maximum(s.max(2),sink[None,:]); p=np.exp(s-m[...,None]); p/= (p.sum(2)+np.exp(sink[None,:]-m))[...,None]
want=np.einsum('bhc,cw->bhw',p,K); got=f(np.fromfile(D+'/sim_out.bin',np.uint16)).reshape(B,H,W).astype(float)
e=got-want; print(name,'max abs err',abs(e).max(),'relative rms',np.sqrt((e**2).mean()/(want**2).mean()),'nan',np.isnan(got).sum())
