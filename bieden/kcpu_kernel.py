import glob, os, subprocess, sys, json, tarfile, time, threading, queue
d = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/stamp.txt', recursive=True) if open(p).read().strip() == 'STAMP']
assert d, 'dataset not ready'
w = '/tmp/b'; os.makedirs(w); tarfile.open(d[0] + '/work.bin').extractall(w); j = json.load(open(d[0] + '/job.json')); n = os.cpu_count(); K, S = MINE, SESSIONS; t0 = time.time(); print('cores', n, flush=True)
for m in ('endplay', 'lightgbm'):
    if subprocess.run([sys.executable, '-c', 'import ' + m], capture_output=True).returncode: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--find-links', w + '/wheels', m], capture_output=True)
O = '/kaggle/working/'; open(O + 'stamp.txt', 'w').write('STAMP'); out = '/tmp/uit'; os.makedirs(out); Q = queue.Queue(); lock = threading.Lock(); done = [0, 0]; hours = float(j.get('hours', 11))
for p in range(K, j['parts'], S): Q.put(p)
def pack():
    with tarfile.open(O + 'new.tgz', 'w:gz') as f: f.add(out, '.')
    os.replace(O + 'new.tgz', O + 'out.tgz')
def work():
    while time.time() - t0 < hours * 3600:
        try: p = Q.get_nowait()
        except queue.Empty: return
        a = dict(part=p, parts=j['parts'], root=w, out=out, **{k: v for k, v in j.get('args', {}).items()})
        for k, v in j.get('split', {}).items(): a[k] = v[0] + (v[1] - v[0]) * p // j['parts']; a[k + '_end'] = v[0] + (v[1] - v[0]) * (p + 1) // j['parts']      # a range cut into equal parts
        try: r = subprocess.run(j['cmd'].format(**a), shell=True, cwd=w, stdout=open(f'{out}/part{p:03d}.log', 'w'), stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PATH=os.path.dirname(sys.executable) + ':' + os.environ['PATH'], **j.get('env', {})), timeout=max(60, 11.5 * 3600 - (time.time() - t0))).returncode
        except subprocess.TimeoutExpired: r = 1
        with lock: done[r != 0] += 1; pack()
T = [threading.Thread(target=work) for _ in range(n)]; [t.start() for t in T]; [t.join() for t in T]; pack()
print(f'parts {done[0]} done, {done[1]} failed, {Q.qsize()} left, {round(time.time() - t0)} s', flush=True)
for f in glob.glob(out + '/part*.log'):
    e = [l.split(':')[0] for l in open(f, errors='replace').read().splitlines() if 'Error' in l][-1:]
    if e: print(e[0][-60:])
