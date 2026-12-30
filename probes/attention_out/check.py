import numpy as np,sys,os,subprocess
F,root,batch=sys.argv[1:4]; B=int(batch); H,W,R,G,K,N,CH=16,576,64,4,512,6144,4
D=f'{root}/b{B}'; g=np.random.default_rng(B)
def b16(x):
    b=np.asarray(x,np.float32).view(np.uint32).astype(np.uint64); return ((b+0x7fff+((b>>16)&1))>>16).astype(np.uint16)
def f(h): return (h.astype(np.uint32)<<16).view(np.float32).astype(float)
def e4m3(c):
    s=1-2.0*(c>>7); e=(c>>3)&15; m=c&7; return s*np.where(e==0,m/8*2.0**-6,(1+m/8)*2.0**(e.astype(float)-7))
def weights(o,i):
    c=g.integers(0,120,(o,i)).astype(np.uint8)|(g.integers(0,2,(o,i)).astype(np.uint8)<<7)
    e=g.integers(-12,-8,(o//128,i//16,128))
    v=e4m3(c)*np.repeat(2.0**e.transpose(0,2,1).reshape(o,i//16),16,1); return c,(e+127).astype(np.uint8),v
th=g.uniform(0,6.28,(B,R//2)); co=np.repeat(np.cos(th),2,1).astype(np.float32); si=(np.repeat(np.sin(th),2,1)*np.tile([1,-1],R//2)).astype(np.float32)
sw=np.zeros((128,R),np.float32); sw[np.arange(R),np.arange(R)^1]=1
want=0; wm=[]
for c in range(CH):
    os.makedirs(f'{D}/{c}',exist_ok=True)
    x=b16(g.normal(0,1,(B,H,W))); wa,sa,va=weights(G*K,H//G*W); wb,sb,vb=weights(N,G*K)
    for n,v in (('x',x),('cosines',co),('sines',si),('swap',b16(sw)),('wa',wa),('sa',sa),('wb',wb),('sb',sb)): v.tofile(f'{D}/{c}/in_{n}.bin')
    z=f(x); t=z[:,:,-R:].copy(); z[:,:,-R:]=t*co[:,None]+t[...,np.arange(R)^1]*si[:,None]
    m=np.concatenate([z[:,k*4:k*4+4].reshape(B,-1)@va[k*K:k*K+K].T for k in range(G)],1); wm.append(m); want=want+m@vb.T
want.astype(np.float32).tofile(D+'/want_out.f32.bin')
if F=='-': sys.exit()
subprocess.run([F,root+'/attention_out.axk',D,str(CH),f'batch={B}'],check=True)
for c in range(CH):
    for n,w in (('middle',wm[c]),('out',want)):
        got=f(np.fromfile(f'{D}/{c}/sim_{n}.bin',np.uint16)).reshape(w.shape); e=got-w; print(B,'chip',c,n,'rel rms',round(np.sqrt((e**2).mean()/(w**2).mean()),5),'bad',(~np.isfinite(got)).sum())
