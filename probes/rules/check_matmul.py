"""python3 check_matmul.py make <folder> <rows> <inputs> <outputs> <fp32: 0 or 1> | check <folder> <rows> <inputs> <outputs> <fp32> <prefix of the output file>"""
import numpy as np, sys, os
mode, D = sys.argv[1:3]; m, k, n, fp32 = map(int, sys.argv[3:7])
def b16(x):
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64); return ((b + 0x7fff + ((b >> 16) & 1)) >> 16).astype(np.uint16)
def f(h): return (h.astype(np.uint32) << 16).view(np.float32).astype(float)
if mode == 'make':
    os.makedirs(D, exist_ok=True); g = np.random.default_rng(m + k + n)
    a = g.normal(size=(m, k)).astype(np.float32)
    (a if fp32 else b16(a)).tofile(D + '/in_a.bin'); b16(g.normal(size=(n, k)) * .02).tofile(D + '/in_w.bin'); sys.exit()
def rows(name, wide): return (np.fromfile(name, np.float32).astype(float) if wide else f(np.fromfile(name, np.uint16)))
want = rows(D + '/in_a.bin', fp32).reshape(m, k) @ rows(D + '/in_w.bin', 0).reshape(n, k).T
got = rows(f'{D}/{sys.argv[7]}out.bin', fp32).reshape(m, n)
print(m, k, n, 'fp32' if fp32 else 'bf16', 'rel rms', round(np.sqrt(((got - want) ** 2).mean() / (want ** 2).mean()), 5), 'bad', (~np.isfinite(got)).sum())
