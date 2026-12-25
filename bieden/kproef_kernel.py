import glob, os, subprocess, sys, json, tarfile, time
d = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/stamp.txt', recursive=True)]
assert d and open(d[0] + '/stamp.txt').read().strip() == 'STAMP', 'dataset not ready'
w = '/tmp/b'; os.makedirs(w); tarfile.open(d[0] + '/robot.bin').extractall(w); j = json.load(open(d[0] + '/job.json')); n = os.cpu_count(); K = PART; t0 = time.time(); print('cores', n, flush=True); bad = []
for x in j['jobs']:
    e = dict(os.environ, OMP_NUM_THREADS='1', PARTS=str(j['sessions'] * n), **{a: str(b) for a, b in x.get('env', {}).items()})
    P = [subprocess.Popen(f'{sys.executable} {w}/robot/{x["script"]} {K * n + i} /kaggle/working/{x["name"]}.{K * n + i:02d}.pt > {w}/{i}.log 2>&1', shell=True, env=e) for i in range(n)]; r = [p.wait() for p in P]; bad += r
    for i in range(n):
        if r[i]: print('failed', i, [l for l in open(f'{w}/{i}.log').read().splitlines() if 'Error' in l][-1:])
    print('done', r, round(time.time() - t0), 's', flush=True)
sys.exit(any(bad))
