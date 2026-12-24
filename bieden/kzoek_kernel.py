import glob, os, subprocess, sys, json, tarfile, gzip, time
d = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/stamp.txt', recursive=True)]
assert d and open(d[0] + '/stamp.txt').read().strip() == 'STAMP', 'dataset not ready'
w = '/tmp/b'; os.makedirs(w); tarfile.open(d[0] + '/robot.bin').extractall(w); j = json.load(open(d[0] + '/job.json')); n = os.cpu_count(); K, S = PART, j['sessions']; t0 = time.time(); print('cores', n, flush=True)
e = dict(os.environ, RD=w + '/robot', OMP_NUM_THREADS='1', **j['env']); A, B = j['from'], j['boards']; N = S * n; P = []
for i in range(n):
    k = K * n + i; a, b = A + B * k // N, A + B * (k + 1) // N
    P.append(subprocess.Popen(f'{sys.executable} robot/toets.py {j["net"]} {a} {b} {i}.pt > {i}.log 2>&1 && {sys.executable} search/sift.py {i}.pt {i}.jsonl >> {i}.log 2>&1', shell=True, cwd=w, env=e))
r = [p.wait() for p in P]
with gzip.open(f'/kaggle/working/part{K}.jsonl.gz', 'wt') as f:
    for i in range(n):
        if r[i] == 0: f.write(open(f'{w}/{i}.jsonl').read())
        else: print('failed', i, [l for l in open(f'{w}/{i}.log').read().splitlines() if 'Error' in l][-1:])
print('done', r, round(time.time() - t0), 's'); sys.exit(max(map(abs, r)) > 0)
