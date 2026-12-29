import glob, os, subprocess, pandas as pd, re, collections
W = os.environ['W']; d = W + '/vt'
r = subprocess.run(['kaggle', 'datasets', 'download', 'xavierfriesen/vugraph-tables', '-p', d, '--unzip'], capture_output=True, text=True); print(r.returncode)
F = sorted(p for p in glob.glob(d + '/**/*', recursive=True) if os.path.isfile(p)); print(len(F), sum(map(os.path.getsize, F)))
cols = collections.Counter(); n = 0
for p in F:
    h = open(p, 'rb').read(2); a = pd.read_csv(p, dtype=str, keep_default_na=False, compression='gzip' if h == b'\x1f\x8b' else None)
    cols[tuple(a.columns)] += 1; n += len(a)
    if p in (F[0], F[30], F[80]):
        print(p[len(W):], a.shape)
        for c in a.columns:
            if re.search('name|player', c, re.I): print('  ', c, 'filled', (a[c] != '').mean()); continue
            v = a[c]; print('  ', c, 'filled', round((v != '').mean(), 3), 'unique', v.nunique(), v.value_counts().head(8).to_dict() if v.nunique() < 40 else v.sample(3, random_state=1).str[:300].tolist())
print(n, cols)
