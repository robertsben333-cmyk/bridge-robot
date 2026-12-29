import subprocess
def sh(*a):
    r = subprocess.run(a, capture_output=True, text=True); print('$', *a[1:]); print(r.stdout, r.stderr[-500:], flush=True); return r.stdout
D = []
for p in range(1, 6):
    o = sh('kaggle', 'datasets', 'list', '-m', '-p', str(p), '--csv'); r = [l.split(',')[0] for l in o.splitlines()[1:] if '/' in l.split(',')[0]]
    D += r
    if not r: break
for d in D: sh('kaggle', 'datasets', 'files', d, '--csv', '--page-size', '200')
K = []
for p in range(1, 8):
    o = sh('kaggle', 'kernels', 'list', '-m', '-p', str(p), '--page-size', '100', '--csv'); r = [l.split(',')[0] for l in o.splitlines()[1:] if '/' in l.split(',')[0]]
    K += r
    if len(r) < 20: break
for k in K:
    if 'rdd' in k or 'vug' in k: sh('kaggle', 'kernels', 'files', k, '--csv')
