import numpy as np
g=np.random.default_rng(5)
def b16(x):
    b=np.asarray(x,np.float32).view(np.uint32).astype(np.uint64); return ((b+0x7fff+((b>>16)&1))>>16).astype(np.uint16)
b16(g.normal(0,1,(16,384))).tofile('in_x.bin'); b16(g.normal(0,.1,(128,3072))).tofile('in_w.bin')
for n,s in (('t',(4,24)),('u',24),('v',24),('r',(4,1))): g.uniform(1,2,s).astype(np.float32).tofile(f'in_{n}.bin')
