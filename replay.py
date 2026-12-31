"""python3 -I replay.py <folder of cases> <runner> [<output prefix, default sim_>]
Runs `<runner> k.axmodel <case>` for each case and compares the output with the simulator's.
A kernel can write a part of a tensor: only bytes that the simulator changed count."""
import numpy as np, sys, os, glob, subprocess
root, runner = sys.argv[1:3]; prefix = sys.argv[3] if len(sys.argv) > 3 else 'sim_'
def values(raw, kind):
    if kind == 'FP32': return np.frombuffer(raw, np.float32).astype(float)
    if kind == 'BF16': return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(float)
    return np.frombuffer(raw, np.int32).astype(float)
bad = 0; cases = sorted(d for d in glob.glob(root + '/*') if os.path.exists(d + '/k.axmodel'))
for d in cases:
    try: ran = subprocess.run([runner, d + '/k.axmodel', d], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired: print('TIMEOUT', os.path.basename(d), flush=True); bad += 1; continue
    line = []
    for o in open(d + '/outputs'):
        name, kind = o.replace('.output', '').replace(' ', '').split(',')[:2]
        try: raw = [open(f'{d}/{p}{name}.bin', 'rb').read() for p in (prefix, 'want_', 'pre_')]
        except FileNotFoundError: line.append(name + ' NO OUTPUT ' + ran.stderr[-200:]); continue
        got, want, pre = (values(r, kind) for r in raw)
        used = np.frombuffer(raw[1], np.uint8) != np.frombuffer(raw[2], np.uint8); used = used.reshape(len(want), -1).any(1)
        got, want = got[used], want[used]
        if kind == 'S32': error = float((got != want).sum()); good = error == 0
        else:
            nan = ~np.isfinite(got) & np.isfinite(want); keep = np.isfinite(want) & ~nan
            error = float(np.sqrt(((got - want)[keep] ** 2).sum() / max((want[keep] ** 2).sum(), 1e-30))); good = not nan.any() and error < 0.003
        line.append(f"{name} {kind} {'ok' if good else 'BAD'} {error:.2g}")
    good = all(' ok ' in l for l in line); bad += not good
    print('ok ' if good else 'BAD', os.path.basename(d), '; '.join(line), flush=True)
print(len(cases), 'cases,', bad, 'bad')
