"""python3 check.py make <folder> | check <folder> <prefix of the output files>"""
import numpy as np,sys
D=sys.argv[2]; f=lambda h:(h.astype(np.uint32)<<16).view(np.float32)
if sys.argv[1]=='make':
    # x = 1 and powers of 2 as values, so each result shows which value the chip used.
    np.full((1,128),0x3f80,np.uint16).tofile(D+'/in_x.bin'); (2.0**np.arange(64)).astype(np.float32).tofile(D+'/in_values.bin'); sys.exit()
for n in ('y','long'):
    got=f(np.fromfile(f'{D}/{sys.argv[3]}{n}.bin',np.uint16)).reshape(64,128); want=2.0**np.arange(64)[:,None]
    bad=np.where((got!=want).any(1))[0]; print(n,'wrong results:',len(bad),'of 64; offsets in the beat:',sorted({int(b)%8*4 for b in bad}),'used values:',[float(np.log2(got[b,0])) for b in bad[:8]])
