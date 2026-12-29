"""Card play per table as numbers: one row of 52 bytes (0-51 = suit SHDC * 13 + rank AKQ..2, 255 = not played), same row numbers as tables/vugraph.py."""
import collections, glob, lzma, os, re, subprocess
import numpy as np, pandas as pd
W = os.environ['W']; d = W + '/vt'; C = {s + r: i * 13 + j for i, s in enumerate('SHDC') for j, r in enumerate('AKQJT98765432')}
subprocess.run(['kaggle', 'datasets', 'download', 'xavierfriesen/vugraph-tables', '-p', d, '--unzip'], capture_output=True, check=True)
F = sorted(p for p in glob.glob(d + '/**/*.tmp', recursive=True) if os.path.isfile(p)); n = 0; out = []; cnt = collections.Counter(); odd = []; extra = None
for p in F:
    h = open(p, 'rb').read(2); a = pd.read_csv(p, dtype=str, keep_default_na=False, compression='gzip' if h == b'\x1f\x8b' else None)
    if extra is None: extra = list(a.columns); print(extra); print('example', a.play.iloc[:3].tolist())
    P = np.full((len(a), 52), 255, np.uint8)
    for i, t in enumerate(a.play):
        w = re.findall(r'[SHDC](?:10|[AKQJT2-9])', t.upper()); w = [x.replace('10', 'T') for x in w]
        if len(w) > 52 or len(set(w)) < len(w): cnt['odd'] += 1; odd.append(t[:200]); continue
        P[i, :len(w)] = [C[x] for x in w]; cnt[len(w)] += 1
    out.append(P); n += len(a)
P = np.concatenate(out); print(n, P.shape, sorted(cnt.items(), key=str), odd[:3])
for k, i in enumerate(range(0, len(P), 500000)):
    b = lzma.compress(P[i:i + 500000].tobytes(), preset=6); open(f'{W}/prive/plays/vugraph-{k}.xz', 'wb').write(b); print(k, len(b))
