import glob, os, shutil, subprocess, time
W, OUT = os.environ['W'], os.environ['OUT']
def sh(*a):
    for k in range(6):
        r = subprocess.run(a, capture_output=True, text=True); t = r.stdout + r.stderr
        if '429' not in t: break
        time.sleep(30 * (k + 1))
    print('$', *a[1:], '\n', t[-3000:], flush=True); return t
for k in ('rdd-vugraph-spelers', 'rdd-v10-kenmerken-c', 'vugraph-pipeline-part-1', 'vugraph-tables-v2', 'vugraph-tables-v1'):
    sh('kaggle', 'kernels', 'files', 'xavierfriesen/' + k, '--csv', '--page-size', '200')
    d = f'{W}/src-{k}'; sh('kaggle', 'kernels', 'pull', 'xavierfriesen/' + k, '-p', d)
    for f in glob.glob(d + '/*'):
        if os.path.getsize(f) < 3e5: shutil.copy(f, f'{OUT}/src-{k}-{os.path.basename(f)}')
sh('kaggle', 'kernels', 'output', 'xavierfriesen/rdd-v10-kenmerken-c', '-p', W + '/kc')
for f in glob.glob(W + '/kc/**/*', recursive=True):
    if os.path.isfile(f):
        print(f, os.path.getsize(f))
        if os.path.getsize(f) < 9e7 and any(x in f for x in ('names', '.log', 'report')): shutil.copy(f, OUT)
