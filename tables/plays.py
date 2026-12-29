"""Card play per table as numbers: one row of 52 bytes (0-51 = suit SHDC * 13 + rank AKQ..2, 255 = not played), same row numbers as tables/vugraph.py."""
import collections, glob, lzma, os, re, subprocess
import numpy as np, pandas as pd
W = os.environ['W']; d = W + '/vt'; C = {s + r: i * 13 + j for i, s in enumerate('SHDC') for j, r in enumerate('AKQJT98765432')}
subprocess.run(['kaggle', 'datasets', 'download', 'xavierfriesen/vugraph-tables', '-p', d, '--unzip'], capture_output=True, check=True)
F = sorted(glob.glob(d + '/**/*.tmp', recursive=True)); F = [p for p in F if os.path.isfile(p)]; K = ['dd', 'dd_after_lead', 'lead_dd', 'lead_gain', 'decl_loss', 'def_gift', 'v_end', 'decl_first_loss_trick', 'decl_loss_S', 'decl_loss_H', 'decl_loss_D', 'decl_loss_C']; o = []; n = 0
for p in F:
    h = open(p, 'rb').read(2); a = pd.read_csv(p, dtype=str, keep_default_na=False, compression='gzip' if h == b'\x1f\x8b' else None); n += len(a)
    if p == F[0]: print(a[K + ['dd_trace', 'hold_S', 'leads_beating', 'tricks', 'n_cards']].head(4).T.to_string())
    o.append(np.stack([pd.to_numeric(a[k], errors='coerce').fillna(-99).clip(-99, 99).astype(np.int8).values for k in K], 1))
o = np.concatenate(o); print(n, o.shape, K); b = lzma.compress(o.T.tobytes(), preset=6); open(f'{W}/prive/plays/vugraph-dd.xz', 'wb').write(b); print(len(b))
