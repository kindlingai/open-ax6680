import numpy as np,sys,os,subprocess
T,R,root,batch=sys.argv[1:5]; B=int(batch); H,W,P,N,K=16,512,64,5120,1280
D=f'{root}/b{B}'; os.makedirs(D,exist_ok=True); g=np.random.default_rng(B)
def b16(x):
    b=np.asarray(x,np.float32).view(np.uint32).astype(np.uint64); return ((b+0x7fff+((b>>16)&1))>>16).astype(np.uint16)
def f(h): return (h.astype(np.uint32)<<16).view(np.float32).astype(float)
def e4m3(c):
    s=1-2.0*(c>>7); e=(c>>3)&15; m=c&7; return s*np.where(e==0,m/8*2.0**-6,(1+m/8)*2.0**(e.astype(float)-7))
def weights(o,i):
    n=-(-o//128); c=g.integers(0,120,(n*128,i)).astype(np.uint8)|(g.integers(0,2,(n*128,i)).astype(np.uint8)<<7); e=g.integers(-12,-8,(n,i//16,128))
    v=e4m3(c)*np.repeat(2.0**e.transpose(0,2,1).reshape(n*128,i//16),16,1); return c[:o],(e+127).astype(np.uint8),v[:o]
th=g.uniform(0,6.28,(B,P//2)); co=np.repeat(np.cos(th),2,1).astype(np.float32); si=(np.repeat(np.sin(th),2,1)*np.tile([-1,1],P//2)).astype(np.float32)
sw=np.zeros((128,P),np.float32); sw[np.arange(P),np.arange(P)^1]=1
x=b16(g.normal(0,1,(B,N))); wa,sa,va=weights(K,N); wk,sk,vk=weights(W,N); wb,sb,vb=weights(H*W,K); qn=g.uniform(.2,2,K).astype(np.float32); kn=g.uniform(.2,2,W).astype(np.float32)
for n,v in (('x',x),('wa',wa),('sa',sa),('wk',wk),('sk',sk),('q_norm',qn),('kv_norm',kn),('wb',wb),('sb',sb),('cosines',co),('sines',si),('swap',b16(sw))): v.tofile(f'{D}/in_{n}.bin')
def norm(v,w): return v/np.sqrt((v**2).mean(-1,keepdims=True)+1e-6)*w
def turn(v):
    v=v.copy(); t=v[...,-P:].copy(); shape=(B,)+(1,)*(v.ndim-2)+(P,); v[...,-P:]=t*co.reshape(shape)+t[...,np.arange(P)^1]*si.reshape(shape); return v
q=turn((norm(f(x)@va.T,qn)@vb.T).reshape(B,H,W)).reshape(B,-1); kv=turn(norm(f(x)@vk.T,kn))
q.astype(np.float32).tofile(D+'/want_q.f32.bin'); kv.astype(np.float32).tofile(D+'/want_kv.f32.bin')
if T=='-': sys.exit()
subprocess.run([T,'build',root+'/attention_in.axk',D+'/k.axmodel','-D',f'batch={B}','-D','inputs=5120','-D','rank_of_query=1280','-D','width=512','-D','epsilon=1e-20'],check=True); subprocess.run([R,D+'/k.axmodel',D],check=True)
for n,w in (('q',q),('kv',kv)):
    got=f(np.fromfile(f'{D}/sim_{n}.bin',np.uint16)).reshape(w.shape); e=got-w; print(B,n,'rel rms',round(np.sqrt((e**2).mean()/(w**2).mean()),5),'bad',(~np.isfinite(got)).sum())
