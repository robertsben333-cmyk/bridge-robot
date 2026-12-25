import glob, os, subprocess, sys, json, tarfile, time
d = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/stamp.txt', recursive=True)]
assert d and open(d[0] + '/stamp.txt').read().strip() == 'STAMP', 'dataset not ready'
w = '/tmp/b'; os.makedirs(w); tarfile.open(d[0] + '/robot.bin').extractall(w); j = json.load(open(d[0] + '/job.json')); n = os.cpu_count(); K, S = PART, j['sessions']; t0 = time.time(); print('cores', n, flush=True)
A, B = j['from'], j['boards']; N = S * n; bad = 0; os.makedirs(w + '/uit')
for v, V in enumerate(j['variants']):                 # every version on the same boards, one version after the other
    P = []
    for i in range(n):
        k = K * n + i; a, b = A + B * k // N, A + B * (k + 1) // N; o = f'{w}/uit/{V["name"]}.{k:02d}'
        P.append(subprocess.Popen([sys.executable, f'{w}/v{v}/robot/toets.py', f'{w}/{j["net"]}', str(a), str(b), o + '.pt'], stdout=open(o + '.log', 'w'), stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1', **V.get('env', {}))))
    r = [p.wait() for p in P]; bad += any(r); print('done', V['name'], r, round(time.time() - t0), 's', flush=True)
    for i in range(n):
        if r[i]: print('failed', i, [l.split(':')[0] for l in open(f'{w}/uit/{V["name"]}.{K * n + i:02d}.log').read().splitlines() if 'Error' in l][-1:])
    with tarfile.open(f'/kaggle/working/part{K}.tgz', 'w:gz') as f: f.add(w + '/uit', 'uit')
sys.exit(bad > 0)
