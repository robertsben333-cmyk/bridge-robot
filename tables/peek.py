import glob, gzip, io, os, pickle, re, subprocess, tarfile, zipfile
import numpy as np, pandas as pd
W = os.environ['W']; pd.set_option('display.width', 250, 'display.max_columns', 60, 'display.max_colwidth', 160)
hide = re.compile('name|player|speler|pair', re.I)
def frame(d, n):
    print('  FRAME', n, d.shape); print('  cols', dict(d.dtypes.astype(str)))
    for r in d.drop(columns=[c for c in d.columns if hide.search(str(c))]).head(2).to_dict('records'): print('   ', str(r)[:1500])
def look(p):
    print('FILE', p[len(W):], os.path.getsize(p), flush=True)
    try:
        if re.search(r'\.(csv|csv\.gz|csv\.gz\.tmp)$', p): frame(pd.read_csv(p, nrows=2000, compression='gzip' if '.gz' in p else None, dtype=str), 'first 2000')
        elif p.endswith('.npz'):
            z = np.load(p, allow_pickle=True)
            for k in z.files: a = z[k]; print('   ', k, a.shape, a.dtype, str(a.reshape(-1)[:3])[:300])
        elif p.endswith('.npy'): a = np.load(p, allow_pickle=True); print('   ', a.shape, a.dtype)
        elif p.endswith('.pkl'):
            o = pd.read_pickle(p)
            if isinstance(o, pd.DataFrame): frame(o, 'pkl')
            else: print('   ', type(o), len(o)); x = o[:2] if isinstance(o, list) else list(o.items())[:2] if isinstance(o, dict) else o; print('   ', str(x)[:1500])
        elif p.endswith('.parquet'): frame(pd.read_parquet(p), 'parquet')
        elif re.search(r'\.(py|md|txt|json)$', p) and os.path.getsize(p) < 30000 and not '/app/' in p: print(open(p, errors='replace').read()[:14000])
    except Exception as e: print('   ERR', repr(e)[:300])
def get(kind, ref, d, f=None):
    d = f'{W}/{d}'; os.makedirs(d, exist_ok=True)
    a = ['kaggle', 'datasets', 'download', ref, '-p', d, '--unzip'] if kind == 'd' else ['kaggle', 'kernels', 'output', ref, '-p', d]
    if f: a += ['-f', f]
    r = subprocess.run(a, capture_output=True, text=True); print('GET', ref, f, r.returncode, r.stderr[-300:], flush=True)
    for z in glob.glob(d + '/**/*.zip', recursive=True): zipfile.ZipFile(z).extractall(d); os.remove(z)
    for b in glob.glob(d + '/**/*.bin', recursive=True):
        try: tarfile.open(b).extractall(b + '.d', filter='data'); os.remove(b)
        except Exception as e: print('not a tar', b, e)
    return d
o = 'xavierfriesen/'
for ref in ['rdd-vkaart4-cons-in', 'rdd-vkaart4-ddcard-in', 'rdd-vkaart-play', 'rdd-vkaart-extra', 'rdd-v10-3-data', 'rdd-v10-3-data2', 'rdd-v10-3-code', 'rdd-v10-3-groepen']:
    d = get('d', o + ref, ref); L = sorted(glob.glob(d + '/**/*', recursive=True)); print('=' * 20, ref, len(L))
    seen = {}
    for p in L:
        if not os.path.isfile(p): continue
        k = re.sub(r'\d+', '#', os.path.basename(p)); seen[k] = seen.get(k, 0) + 1
        if '/app/' in p or seen[k] > 1: print('file', p[len(W):], os.path.getsize(p))
        else: look(p)
d = get('d', o + 'vugraph-tables', 'vt', 'v3_tables_080000.csv/tables_080000.csv.gz.tmp')
for p in glob.glob(d + '/**/*', recursive=True):
    if os.path.isfile(p): look(p)
d = get('k', o + 'rdd-vugraph-spelers', 'sp')
for p in glob.glob(d + '/**/*', recursive=True):
    if os.path.isfile(p): look(p)
