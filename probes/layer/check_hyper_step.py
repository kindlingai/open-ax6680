import numpy as np,sys,os,subprocess
T,R,root,batch=sys.argv[1:5]; B=int(batch); C=4; N=5120; M=24
EPS=1e-20
D=f'{root}/b{B}'; os.makedirs(D,exist_ok=True); g=np.random.default_rng(B)
def b16(x):
    b=np.asarray(x,np.float32).view(np.uint32).astype(np.uint64); return ((b+0x7fff+((b>>16)&1))>>16).astype(np.uint16)
def f(h): return (h.astype(np.uint32)<<16).view(np.float32).astype(float)
last=b16(g.normal(0,.7,(B,N))); post=g.uniform(0,2,(B,C)).astype(np.float32); comb=g.dirichlet(np.ones(C),(B,C)).astype(np.float32)
proj=b16(g.normal(0,.01,(M,C*N))); factor=np.repeat(g.uniform(.5,3,3),[C,C,C*C]).astype(np.float32); base=g.normal(0,1,M).astype(np.float32); norm=g.uniform(.2,2,N).astype(np.float32); h=g.normal(0,3,(B,C,N)).astype(np.float32)
for n,v in (('last',last),('post',post),('comb',comb),('proj',proj),('factor',factor),('base',base),('norm',norm),('hyper',h)): v.tofile(f'{D}/in_{n}.bin')
subprocess.run([T,'build',root+'/hyper_step.axk',D+'/k.axmodel','-D','hidden=5120','-D','epsilon=1e-20','-D',f'batch={B}'],check=True); subprocess.run([R,D+'/k.axmodel',D],check=True)
H=post[:,:,None].astype(float)*f(last)[:,None]+np.einsum('bcj,bjd->bcd',comb.astype(float),h.astype(float))
def rate(x): return 1/np.sqrt((x**2).mean(-1,keepdims=True)+EPS)
F=H.reshape(B,-1); mix=(F@f(proj).T)*rate(F)*factor+base; pre=1/(1+np.exp(-mix[:,:C]))+1e-6; x=np.einsum('bc,bcd->bd',pre,H); y=x*rate(x)*norm
got={'hyper':np.fromfile(D+'/sim_hyper.bin',np.float32).reshape(B,C,N),'mixes':np.fromfile(D+'/sim_mixes.bin',np.float32).reshape(B,M),'y':f(np.fromfile(D+'/sim_y.bin',np.uint16)).reshape(B,N)}
for n,w in (('hyper',H),('mixes',mix),('y',y)):
    e=got[n]-w; print(B,n,'max abs',abs(e).max(),'rel rms',np.sqrt((e**2).mean()/(w**2).mean()),'nan',np.isnan(got[n]).sum())
