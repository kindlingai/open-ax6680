import struct,random,math,os,sys,subprocess
import numpy as np
np.seterr(all='ignore')
T,root=sys.argv[1:]
R,C=8,64
rnd=np.random.default_rng(7)
def bf16(shape):
    m=rnd.uniform(1,2,shape)*np.exp2(rnd.integers(-6,6,shape))*rnd.choice([-1,1],shape)
    return to16(m.astype(np.float32))
def to16(x):
    x=np.asarray(x,dtype=np.float32); b=x.view(np.uint32).astype(np.uint64)
    r=(b+0x7fff+((b>>16)&1))>>16
    return np.where(np.isnan(x),0x7fc0,r).astype(np.uint16)
def f32(h): return (h.astype(np.uint32)<<16).view(np.float32)
SPECIAL=[0.0,-0.0,math.inf,-math.inf,1e-39,-1e-39,3e38,-3e38]
a,b,c=bf16((R,C)),bf16((R,C)),bf16((R,C))
sp=to16(np.array(SPECIAL,np.float32))
a[7]=np.tile(sp,8); b[7]=np.repeat(sp,8); c[7]=np.repeat(sp,8)
A,B,Cc=f32(a),f32(b),f32(c)
K=np.float32(10)
d=lambda x:x.astype(np.float64)
J={'add':lambda p,q:p+q,'sub':lambda p,q:p-q,'min':np.minimum,'max':np.maximum}
F=[]
for n in ('add','sub','min','max'): F.append((n,2,J[n]))
F.append(('div',2,None))
for n in ('sub','min','max'): F.append(('mul_'+n,3,J[n]))
L=[]
def probe(name,src,outs,note):
    i=len(L)+1; name=f"p{i:02}_{name}"; D=os.path.join(root,name); os.makedirs(D,exist_ok=True)
    open(D+'/kernel.axk','w').write(f"kernel {name}\n"+src)
    for n,v in (('a',a),('b',b),('c',c)): v.astype('<u2').tofile(f"{D}/in_{n}.bin")
    for n,(ty,v) in outs.items():
        if v is not None: v.tofile(f"{D}/out_{n}.{ty}.bin")
    subprocess.run([T,'build',D+'/kernel.axk',D+'/kernel.asm'],check=True)
    L.append(f"{i}\t{name}\t{note}")
IN="input a bf16[8, 64]\ninput b bf16[8, 64]\ninput c bf16[8, 64]\nconst ten = teng.fp32(10.0)\nconst ten16 = teng.value(10.0)\nconst low16 = teng.value(-10.0)\nconst one32 = teng.fp32(1.0)\nconst silu = teng.silu_table()\n"
LD="    x = load a\n    w = load b\n    v = load c\n    limit = load ten\n    limit16 = load ten16\n    low = load low16\n"
for n,k,f in F:
    if n=='div':
        full=(A/B).astype(np.float32); one=(A/K).astype(np.float32); call=('x, w','x, limit')
    elif k==2:
        full=f(d(A),d(Cc)).astype(np.float32); one=f(d(A),float(K)).astype(np.float32); call=('x, v','x, limit')
    else:
        full=f(d(A)*d(B),d(Cc)).astype(np.float32); one=f(d(A)*d(B),float(K)).astype(np.float32); call=('x, w, v','x, w, limit')
    src=IN+"output y fp32[8, 64]\noutput z bf16[8, 64]\nsegment {\n"+LD+f"    buffer r fp32[8, 64]\n    buffer s bf16[8, 64]\n    r[:] = teng.{n}({call[0]})\n    s[:] = teng.{n}({call[1]})\n    y[:] = store r\n    z[:] = store s\n}}\n"
    probe(n,src,{'y':('fp32',full),'z':('bf16',to16(one))},'two arrays to fp32, and one bound of 10.0 (fp32) to bf16')
for n in ('min','max'):
    src=IN+"output y fp32[8, 1]\noutput z fp32[2, 1]\nsegment {\n"+LD+f"    one = load one32\n    buffer e fp32[8, 64]\n    e[:] = teng.mul(x, one)\n    buffer r fp32[8, 1]\n    r[:] = teng.row_{n}(e)\n    buffer s fp32[2, 1]\n    s[:] = teng.row_{n}(e[2..4, :])\n    y[:] = store r\n    z[:] = store s\n}}\n"
    g=getattr(np,n); probe('row_'+n,src,{'y':('fp32',g(A,axis=1)),'z':('fp32',g(A[2:4],axis=1))},'the smallest or largest value of each row, with 8 rows and 2 rows')
SI="    table = load silu\n"
for n,b0 in (('min','limit16'),('max','low')):
    src=IN+"output y bf16[8, 64]\noutput z bf16[8, 64]\nsegment {\n"+LD+SI+f"    buffer plain bf16[8, 64]\n    plain[:] = teng.silu(table, x)\n    r = teng.silu_{n}(table, x, {'limit16' if n=='min' else 'one16'})\n    s = teng.{n}(plain, {'limit16' if n=='min' else 'one16'})\n    y[:] = store r\n    z[:] = store s\n}}\n"
    if n=='max': src=src.replace("const silu","const one = teng.value(1.0)\nconst silu").replace(SI,SI+"    one16 = load one\n")
    probe('silu_'+n,src,{'y':('bf16',None),'z':('bf16',None)},'y: silu with a bound in one job. z: the same in two jobs. y must be equal to z')
src=IN+"output y bf16[8, 64]\nsegment {\n"+LD+SI+"    gate = teng.silu_min(table, x, limit16)\n    up = teng.max(v, low)\n    up2 = teng.min(up, limit16)\n    r = teng.mul(gate, up2)\n    y[:] = store r\n}\n"
probe('clamped_gate',src,{'y':('bf16',None)},'min(silu(a), 10) * clamp(c, -10, 10) in 4 jobs')
open(root+'/MANIFEST.tsv','w').write("order\tprobe\tnote\n"+"\n".join(L)+"\n")
