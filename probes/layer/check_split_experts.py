"""python3 check.py <fabrun or -> <folder with split_experts.axk> <batch> <slices per chip>"""
import numpy as np,sys,os,subprocess
F,root,B,SL=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); SH=int(sys.argv[5]) if len(sys.argv)>5 else 0; N,CH=5120,4; P=N//128
D=f'{root}/b{B}s{SL}h{SH}'; g=np.random.default_rng(B*100+SL)
def b16(x):
    b=np.asarray(x,np.float32).view(np.uint32).astype(np.uint64); return ((b+0x7fff+((b>>16)&1))>>16).astype(np.uint16)
def f(h): return (h.astype(np.uint32)<<16).view(np.float32).astype(float)
V=np.array([0,.5,1,1.5,2,3,4,6]); V=np.concatenate([V,-V])
def e4m3(c): e=(c>>3)&15; m=c&7; return np.where(e==0,m/8*2.0**-6,(1+m/8)*2.0**(e.astype(float)-7))
def weights(o,i):
    """Codes [o, i/2] with the first input in the low bits, scales [o, i/16], values [o, i]."""
    c=g.integers(0,16,(o,i)).astype(np.uint8); s=g.integers(0x18,0x30,(o,i//16)).astype(np.uint8)
    return (c[:,::2]|c[:,1::2]<<4),s,V[c]*np.repeat(e4m3(s),16,1)
def order(s):
    """Scales [outputs, groups] to [outputs/128, groups/2, 128, 2]."""
    o,n=s.shape; return s.reshape(o//128,128,n//2,2).transpose(0,2,1,3)
x=b16(g.normal(0,1,(B,N))); want=0
for c in range(CH):
    os.makedirs(f'{D}/{c}',exist_ok=True); scale=g.uniform(.05,.3,(SL,2)).astype(np.float32); fac=(g.uniform(.1,1,(SL,B))*(g.random((SL,B))<.6)).astype(np.float32)
    W=lambda n,v: v.tofile(f'{D}/{c}/in_{n}.bin')
    W('x',x); W('scale',scale); W('factor',fac)
    for s in range(SL):
        w,sc,v=weights(256,N); d,ds,dv=weights(N,128)
        W(f'gate_up{s}',w); W(f'gate_up_scales{s}',order(sc)); W(f'down{s}',d); W(f'down_scales{s}',order(ds))
        p=f(x)@v.T; a=p[:,:128]*scale[s,0]; u=np.clip(p[:,128:]*scale[s,1],-10,10); a=np.minimum(a,10); h=a/(1+np.exp(-a))*u*fac[s][:,None]; want=want+h@dv.T
def shared(o,i,deviation):
    """FP8 weights with one E8M0 scale for 16 inputs of one output: codes, scales, values."""
    c=(g.integers(0,2,(o,i))<<7|g.integers(0x20,0x48,(o,i))).astype(np.uint8); s=g.integers(120,125,(o//128,i//16,128)).astype(np.uint8)
    v=np.where(c>>7,-1,1)*e4m3(c&127); return c,s,v*np.repeat(2.0**(s.astype(float)-127),16,1).transpose(0,2,1).reshape(o,i)*1.0
for c in range(CH if SH else 0):
    W=lambda n,v: v.tofile(f'{D}/{c}/in_{n}.bin')
    a,b,d=shared(SH*128,N,1),shared(SH*128,N,1),shared(N,SH*128,1)
    for n,t in (('shared_gate',a),('shared_up',b),('shared_down',d)): W(n,t[0]); W(n+'_scales',t[1])
    p=np.minimum(f(x)@a[2].T,10); want=want+(p/(1+np.exp(-p))*np.clip(f(x)@b[2].T,-10,10))@d[2].T
want.astype(np.float32).tofile(D+'/want_y.f32.bin')
if F=='-': sys.exit()
subprocess.run([F,root+'/split_experts.axk',D,str(CH),f'batch={B}',f'slices={SL}',f'shared={SH}',f'up_buffers={3 if SH else 4}'],check=True)
for c in range(CH):
    got=f(np.fromfile(f'{D}/{c}/sim_y.bin',np.uint16)).reshape(want.shape); e=got-want; print(B,SL,'chip',c,'rel rms',round(np.sqrt((e**2).mean()/(want**2).mean()),5),'bad',(~np.isfinite(got)).sum())
