import csv, glob, gzip, os, re, subprocess, tarfile, pandas as pd
W, OUT = os.environ['W'], os.environ['OUT']
R = lambda *a: print(a[1:4], subprocess.run(a, capture_output=True, text=True).returncode, flush=True)
R('kaggle', 'datasets', 'download', 'xavierfriesen/vugraph-tables', '-p', W + '/vt', '--unzip')
R('kaggle', 'kernels', 'output', 'xavierfriesen/rdd-v10-kenmerken-c', '-p', W + '/kc')
n = 0; o = []
for p in sorted(p for p in glob.glob(W + '/vt/**/*.tmp', recursive=True) if os.path.isfile(p)):
    a = pd.read_csv(p, dtype=str, keep_default_na=False, compression='gzip' if open(p, 'rb').read(2) == b'\x1f\x8b' else None)
    b = a[['seg', 'board', 'room']].copy(); b.insert(0, 'id', range(n + 1, n + len(a) + 1)); n += len(a); o.append(b)
pd.concat(o).to_csv(OUT + '/vugraph_rows.csv.gz', index=False); print('rows', n, 'columns', list(a.columns))
with tarfile.open(W + '/kc/lin_all.tar.gz') as t, gzip.open(OUT + '/vugraph_segments.csv.gz', 'wt', encoding='utf-8', newline='') as g:
    w = csv.writer(g); w.writerow(['seg', 'vg', 'pn']); k = 0
    for m in t:
        if not m.isfile(): continue
        x = t.extractfile(m).read().decode('latin-1').replace('\r', '').replace('\n', ''); k += 1
        v = re.search(r'(?:^|\|)vg\|([^|]*)', x); pn = re.search(r'(?:^|\|)pn\|([^|]*)', x)
        w.writerow([os.path.basename(m.name)[:-4], v[1] if v else '', pn[1] if pn else ''])
print('LIN files', k)
