import glob, os, subprocess, sys, json, tarfile, time
d = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/stamp.txt', recursive=True)]
assert d and open(d[0] + '/stamp.txt').read().strip() == 'STAMP', 'dataset not ready'
w = '/tmp/b'; os.makedirs(w); tarfile.open(d[0] + '/robot.bin').extractall(w); j = json.load(open(d[0] + '/job.json')); n = os.cpu_count(); K, S = PART, j['sessions']; O = '/kaggle/working'; t0 = time.time(); print('cores', n, flush=True)
e = dict(os.environ, OMP_NUM_THREADS='1', PIDGIN=w + '/pidgin', PIDLOG='1', **j['env']); bank, match = [w + '/' + f for f in j['files'][:2]]; py = [sys.executable, '-W', 'ignore']
if j.get('check') and K == 0: r = subprocess.run(py + ['robot/pid.py', match, str(j['check'])], cwd=w, env=e, capture_output=True, text=True); open(O + '/check.txt', 'w').write(r.stdout[-3000:] + r.stderr[-3000:])
NEW = j.get('new'); py_ = sys.version.split()[0]; NEW and print('python', py_, 'solver', subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--find-links', w + '/wheels', 'endplay', *[]], capture_output=True, text=True).returncode, subprocess.run([sys.executable, '-c', 'import endplay.dds'], capture_output=True, text=True).stderr[-300:], flush=True)
A, B = j['from'], j['deals']; N = S * n; P = []
for i in range(n):
    k = K * n + i; a, b = (A + B * k, A + B * (k + 1)) if NEW else (A + B * k // N, A + B * (k + 1) // N); P.append(subprocess.Popen(py + ['robot/gather.py', j['net'], 'new' if NEW else bank, str(a), str(b), f'{O}/g{k}.pt'], cwd=w, env=e, stdout=open(f'{O}/g{k}.txt', 'w'), stderr=subprocess.STDOUT))
r = [p.wait() for p in P]; [subprocess.run(['xz', '-9', f]) for f in glob.glob(O + '/g*.pt')]; print('done', r, round(time.time() - t0), 's'); sys.exit(max(map(abs, r)) > 0)
