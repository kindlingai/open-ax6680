"""python3 check_heads.py make|check <folder> <case> [<prefix of the output file>]
Cases are in CASES. `make` writes the inputs, the file `constants` and the file `defines`."""
import numpy as np, sys, os
CASES = {  # kernel, rows, heads, key heads, width, slots, context
    'append_1': ('append', 1, 1, 1, 1024, 4, 4096), 'append_64': ('append', 64, 1, 1, 1024, 4, 4096),
    'rope_1': ('rope', 1, 16, 16, 128, 1, 40960), 'rope_64': ('rope', 64, 16, 16, 128, 1, 40960),
    'attention_1': ('attention', 1, 16, 8, 128, 4, 4096), 'attention_64': ('attention', 64, 16, 8, 128, 4, 4096),
    'attention_9': ('attention', 9, 6, 2, 80, 3, 304),
}
mode, D, case = sys.argv[1:4]; kernel, m, heads, kv, width, slots, context = CASES[case]
SCALE, THETA = width ** -0.5, 1e6
def b16(x):
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64); return ((b + 0x7fff + ((b >> 16) & 1)) >> 16).astype(np.uint16)
def f(h): return (h.astype(np.uint32) << 16).view(np.float32).astype(float)
def read(name, *shape): return f(np.fromfile(name, np.uint16)).reshape(shape)
def ids(name): return np.fromfile(f'{D}/in_{name}.bin', np.int32)
def turn_words():
    pairs = width // 2; words = np.zeros((6, pairs), np.int32)
    for digit in range(3):
        turns = 1 / THETA ** (2 * np.arange(pairs) / width) / (2 * np.pi) * 256. ** digit; turns -= np.round(turns)
        exact = np.round(turns * 2 ** 14) / 2 ** 14
        words[digit] = exact.astype(np.float32).view(np.int32)
        words[3 + digit] = ((((turns - exact).astype(np.float32).view(np.uint32) + 255) & ~np.uint32(511))).view(np.int32)
    return ', '.join(map(str, words.ravel()))
if mode == 'make':
    os.makedirs(D, exist_ok=True); g = np.random.default_rng(m + heads + width)
    put = lambda name, x: x.tofile(f'{D}/in_{name}.bin')
    normal = lambda *shape: b16(g.normal(size=shape))
    # Each slot has its own length, and its rows are in sequence.
    slot = np.arange(m) % slots; position = np.arange(m) // slots + (np.array([context - 40, 1500, 9, 130])[slot] % (context - 32))
    put('slot', slot.astype(np.int32)); put('position', position.astype(np.int32))
    sizes = dict(batch=m, width=width); text = ''
    if kernel == 'append':
        put('x', normal(m, width)); sizes.update(slots=slots, context=context, rows=min(m, 64))
    elif kernel == 'rope':
        put('x', normal(m * heads, width)); put('weight', b16(1 + g.normal(size=width) * .1))
        sizes.update(heads=heads, norm=1, weighted=1, n_cores=4 if m >= 4 else 1, rows=max(1, min(16, m // 4)))
        text = f'const turn_words = sdma.words({turn_words()})\nconst mean = teng.fp32({1 / width})\nconst epsilon = teng.fp32(0.000001)\n'
    else:
        put('q', normal(m, heads, width)); put('k', normal(slots * context, kv, width)); put('v', normal(slots * context, kv, width))
        sizes.update(heads=heads, kv_heads=kv, slots=slots, context=context, keys=context, rows=m, products=min(4, -(-context // 128)))
        text = f'const scale = teng.fp32({SCALE})\n'
    open(D + '/constants', 'w').write(text); open(D + '/defines', 'w').write(' '.join(f'-D {k}={v}' for k, v in sizes.items())); open(D + '/kernel', 'w').write(kernel); sys.exit()
out = f'{D}/{sys.argv[4]}' + ('kept.bin' if kernel == 'append' else 'out.bin')
if kernel == 'append':
    got = read(out, slots * context, width); at = ids('slot') * context + ids('position'); want = read(D + '/in_x.bin', m, width)
    other = np.delete(got, at, 0); got = got[at]; print('other rows with data:', int((other != 0).any(1).sum()))
elif kernel == 'rope':
    x = read(D + '/in_x.bin', m, heads, width); x = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6) * read(D + '/in_weight.bin', width)
    angle = ids('position')[:, None, None] / THETA ** (2 * np.arange(width // 2) / width); a, b = np.split(x, 2, -1)
    want = np.concatenate([a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)], -1); got = read(out, m, heads, width)
else:
    q = read(D + '/in_q.bin', m, heads, width); k, v = (np.repeat(read(f'{D}/in_{n}.bin', slots, context, kv, width), heads // kv, 2) for n in 'kv')
    want = np.zeros_like(q); got = read(out, m, heads, width)
    for r, (s, p) in enumerate(zip(ids('slot'), ids('position'))):
        w = np.einsum('hd,thd->ht', q[r], k[s, :p + 1]) * SCALE; w = np.exp(w - w.max(1, keepdims=True)); want[r] = np.einsum('ht,thd->hd', w / w.sum(1, keepdims=True), v[s, :p + 1])
print(case, 'rel rms', round(float(np.sqrt(((got - want) ** 2).mean() / (want ** 2).mean())), 5), 'bad', int((~np.isfinite(got)).sum()))
