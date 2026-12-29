"""A CPU batch on Modal. Settings in bieden/modal.json: job, store (private branch for the results), ref + paths (private tree), cmd with {root} {out} {part}, env, parts (number, or a list),
dollars (stops by itself before this amount), machines (at once), hours. One call = two parts side by side on one physical core (two threads). Parts that are stored already are skipped.
Public log: numbers and names of errors only. Results, logs and what the account says about its use go to modal/JOB/ on the private branch."""
import base64, io, json, os, shutil, subprocess, sys, tarfile, threading, time
from concurrent.futures import ThreadPoolExecutor
import modal
J = json.load(open('bieden/modal.json')); H = os.path.expanduser('~'); D = H + '/data'; T0 = time.time(); CORE, GIB = 1.31e-5, 2.22e-6; git = lambda *a: subprocess.run(['git', '-C', D, *a], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--depth', '1', '-b', J['store'], f"https://x-access-token:{os.environ['DATA_TOKEN']}@github.com/robertsben333-cmyk/bridge-robot-data.git", D], check=True, stderr=subprocess.DEVNULL); git('config', 'user.name', 'bot'); git('config', 'user.email', 'bot@users.noreply.github.com')
assert not any('exam' in p for p in J['paths']), 'exam boards stay at home'
git('fetch', '-q', '--depth', '1', 'origin', J['ref']); os.makedirs(H + '/b/v'); subprocess.run(f"git -C {D} archive {J['ref']} {' '.join(J['paths'])} | tar x --exclude='exam*.json' -C {H}/b/v", shell=True, check=True)
subprocess.run(['tar', 'czf', H + '/work.tgz', '-C', H + '/b', '.'], check=True); O = f"{D}/modal/{J['job']}"; os.makedirs(O, exist_ok=True)
image = modal.Image.debian_slim(python_version='3.12').pip_install('torch==2.15.0', index_url='https://download.pytorch.org/whl/cpu').pip_install('numpy==2.0.2', 'scipy==1.18.1', 'endplay==0.5.12', 'lightgbm==4.7.0', 'pyyaml==6.0.5').apt_install('libgomp1').add_local_file(H + '/work.tgz', '/work.tgz')
app = modal.App('bridge-cpu', image=image)

@app.function(cpu=(1.0, 1.0), memory=2048, timeout=3600, retries=0, max_containers=J.get('machines', 20), scaledown_window=5, serialized=True)
def pair(cmd, env, parts):
    import io, os, resource, subprocess, tarfile, time
    if not os.path.exists('/tmp/w/ok'): os.makedirs('/tmp/w'); tarfile.open('/work.tgz').extractall('/tmp/w'); open('/tmp/w/ok', 'w').close()
    t = time.time(); R = []
    for p in parts: o = f'/tmp/o{p}'; os.makedirs(o, exist_ok=True); R.append((p, o, subprocess.Popen(cmd.format(root='/tmp/w', out=o, part=p), shell=True, stdout=open(f'{o}/part{p:04d}.log', 'w'), stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', **env))))
    out = []
    for p, o, q in R:
        code = q.wait(); s = time.time() - t; b = io.BytesIO()
        with tarfile.open(fileobj=b, mode='w:gz') as f: f.add(o, '.')
        out.append((p, code, round(s, 1), b.getvalue()))
    return out, time.time() - t, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2 ** 20

def account(when):      # private file only
    r = {}
    for c in (['summary'], ['rates'], ['report', '--for', 'this month', '--show-resources']):
        q = subprocess.run([sys.executable, '-m', 'modal', 'billing', *c, '--json'], capture_output=True, text=True); r[c[0]] = q.stdout if q.returncode == 0 else 'refused: ' + q.stderr[-400:]
    json.dump(r, open(f'{O}/account-{when}.json', 'w'), indent=1); print('account', when, {k: 'refused' if v.startswith('refused') else 'read' for k, v in r.items()}, flush=True)

def store():
    git('add', 'modal'); subprocess.run(['git', '-C', D, 'commit', '-qm', f"Modal batch {J['job']}"], stdout=subprocess.DEVNULL)
    for i in range(5):
        try: git('pull', '-q', '--rebase', 'origin', J['store']); git('push', '-q', 'origin', J['store']); return
        except subprocess.CalledProcessError: time.sleep(5 + 5 * i)
    raise SystemExit('results not stored')

done = set(json.load(open(O + '/done.json'))) if os.path.exists(O + '/done.json') else set(); todo = [p for p in (range(J['parts']) if isinstance(J['parts'], int) else J['parts']) if p not in done]; L = [todo[i:i + 2] for i in range(0, len(todo), 2)]
S = dict(cost=0., busy=0, n=0, bad=0, sec=[], mem=[], err={}, stop=0); lock = threading.Lock(); M = J.get('machines', 20)
def one(parts):
    with lock:
        ahead = (S['cost'] / max(S['n'], 1) if S['n'] else .06) * (S['busy'] + 1)      # what is under way costs as much as what is done
        if S['cost'] + ahead > J['dollars'] or time.time() - T0 > J.get('hours', 5) * 3600 or S['bad'] >= 6: S['stop'] += 1; return
        S['busy'] += 1
    try:
        out, s, mem = pair.remote(J['cmd'], J['env'], parts)
        with lock:
            S['cost'] += 1.2 * (s + 12) * (CORE + GIB * max(2, 2 * mem)); S['n'] += 1; S['sec'].append(s); S['mem'].append(mem)      # both processes together at most twice the larger one; 12 s for starting, 1.2 measured against the account in the pilot
            for p, code, sec, b in out:
                if code: S['bad'] += 1; os.makedirs(O + '/failed', exist_ok=True)
                tarfile.open(fileobj=io.BytesIO(b)).extractall(O + ('/failed' if code else ''), filter='data')
                if not code: done.add(p)
    except Exception as x:
        with lock: S['bad'] += 1; S['err'][type(x).__name__] = S['err'].get(type(x).__name__, 0) + 1; S['cost'] += .03
    finally:
        with lock: S['busy'] -= 1
account('before'); code = 0
try:
    with app.run():
        with ThreadPoolExecutor(M) as ex: list(ex.map(one, L))
except Exception as x: print('stopped by', type(x).__name__); open(O + '/error.txt', 'w').write(repr(x)); code = 1
json.dump(sorted(done), open(O + '/done.json', 'w')); json.dump({k: v for k, v in S.items() if k != 'busy'}, open(f"{O}/numbers-{os.environ.get('GITHUB_RUN_ID', 0)}.json", 'w')); account('after'); store()
q = sorted(S['sec']) or [0]; print(f"{len(done)} parts stored, {S['bad']} failed, {S['stop']} pairs not started, errors {S['err']}, middle {q[len(q) // 2]:.0f} s a pair, most memory {max(S['mem'] or [0]):.1f} GB, about {S['cost']:.2f} dollars, {time.time() - T0:.0f} s"); sys.exit(code or bool(S['bad']))
