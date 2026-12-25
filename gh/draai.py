"""Een wedstrijd op GitHub. De opdracht staat in opdracht.json; een push naar een tak run/... start hem.

  plan                  verdeelt de spellen over hoogstens 20 machines
  speel DEEL AANTAL     speelt het deel van deze machine
  tel                   voegt alles samen, vergelijkt, en bewaart de spellen in bridge-robot-data

opdracht.json: variant (naam uit bench/varianten.py), van, tot (spel tot, niet meegeteld), basis (bewaarde variant om na te spelen,
of leeg voor hele spellen), map (map met bewaarde spellen in bridge-robot-data/spellen), als (naam waaronder dit resultaat bewaard wordt),
naar (map waarin het bewaard wordt, anders map).

Met "soort": "poort" speelt hij geen wedstrijd, maar maakt hij leergegevens met bench.poort maak; die komen in <naar>/<als>.jsonl (als: poort.w0)."""
import glob, json, math, os, subprocess, sys
O = {'basis': '', 'map': 'gh', **json.load(open('opdracht.json'))}; POORT = O.get('soort') == 'poort'; VG = O.get('soort') == 'vugraph'; MT = O.get('soort') == 'meting'; O['map'] = 'vugraph' if VG else O['map']; O.setdefault('als', 'poort.w0' if POORT else O['variant']); O.setdefault('naar', O['map'])
A, B = O['van'], O['tot']; W = os.path.abspath('werk'); BRON = os.path.join('prive', 'spellen', O['map']); PY = os.path.expanduser('~/venv/bin/python')
def lees(patroon):
    D = {}
    for f in sorted(glob.glob(patroon)):
        for l in open(f):
            r = json.loads(l); D[r['i']] = r
    return D
def schrijf(D, f):
    with open(f, 'w') as o: o.writelines(json.dumps(D[i]) + '\n' for i in sorted(D))
def omgeving(): return {**os.environ, 'ROBOTLAB_HOME': os.path.abspath('robotlab'), 'ATEN_CPU_CAPABILITY': 'avx2', 'BEN_HOME': os.path.expanduser('~/ben')}   # avx2: elke machine rekent gelijk
def indeling(): n = B - A; m = min(int(O.get('machines', 20)), n); return m, min(4, math.ceil(n / m))
def plan():
    assert A < B and all(c not in O['als'] + O['map'] + O['naar'] for c in '/\\'), 'opdracht klopt niet'
    m, p = indeling(); print(f'{B - A} spellen, {m} machines, {p} tegelijk per machine')
    with open(os.environ['GITHUB_OUTPUT'], 'a') as o: o.write(f'delen={json.dumps(list(range(m)))}\naantal={m}\n')
def speel(d, m):
    os.makedirs(W, exist_ok=True); schrijf(lees(f'{BRON}/bod.jsonl'), f'{W}/bod.w0.jsonl'); p = indeling()[1]; x = []
    if O['basis']: schrijf(lees(f"{BRON}/{glob.escape(O['basis'])}.jsonl"), f'{W}/oud.w0.jsonl'); x = ['oud']
    if 'heel=1' in O['variant']: subprocess.run([PY, '-m', 'pip', 'install', '-q', 'onnx', 'onnxscript'], check=True)
    subprocess.run([PY, '-W', 'ignore', '-m', 'bench.speel', O['variant'], str(A), str(B), W, str(m * p), *x], cwd='robot', check=True, env={**omgeving(), 'DEEL': f'{d}/{m}', 'ALLEEN': O.get('alleen', ''), 'KANT': O.get('kant', ''), **({'NASPEEL_TOT': '1'} if O.get('uitkomst') else {})})
    D = lees(f"{W}/{glob.escape(O['variant'])}.w*.jsonl"); f = [r for r in D.values() if 'fout' in r]; print(len(D), 'spellen klaar,', len(f), 'fouten'); [print(r['i'], r['fout']) for r in f]
    schrijf(D, f'deel{d}.jsonl')
def poort(d, m):
    p = indeling()[1]; os.makedirs(W, exist_ok=True); schrijf({i: r for i, r in lees(f'{BRON}/bod.jsonl').items() if A <= i < B and (i - A) // p % m == d}, f'{W}/bod.w0.jsonl')   # elk proces van bench.poort krijgt zo even veel
    subprocess.run([PY, '-W', 'ignore', '-m', 'bench.poort', 'maak', str(A), str(B), W, str(p)], cwd='robot', check=True, env=omgeving())
    D = lees(f'{W}/poort.w*.jsonl'); print(len(D), 'spellen klaar,', sum('fout' in r for r in D.values()), 'fouten'); [print(r['i'], r['fout']) for r in D.values() if 'fout' in r]; schrijf(D, f'deel{d}.jsonl')
def vugraph(d, m):
    p = indeling()[1]; os.makedirs(W, exist_ok=True); T = [x for j, x in enumerate(open('prive/spellen/vugraph/tafels.jsonl')) if A <= j < B and (j - A) % m == d]; open(f'{W}/tafels.jsonl', 'w').writelines(T)
    subprocess.run([PY, '-W', 'ignore', '-m', 'bench.vugraph', 'speel', O['variant'], '0', str(len(T)), W, str(p)], cwd='robot', check=True, env=omgeving())
    D = lees(f"{W}/{glob.escape(O['variant'])}.w*.jsonl"); print(len(D), 'tafels klaar,', sum('fout' in r for r in D.values()), 'fouten'); schrijf(D, f'deel{d}.jsonl')
def telvugraph(N, goed):
    schrijf(N, f'{W}/nieuw.w0.jsonl'); import shutil; shutil.copy('prive/spellen/vugraph/tafels.jsonl', W); x = []
    if O['basis']: schrijf(lees(f"prive/spellen/vugraph/{glob.escape(O['basis'])}.jsonl"), f'{W}/oud.w0.jsonl'); x = ['oud']
    t = [f"**{O['als']}** (vugraph), tafels {A} tot {B}: {len(goed)} klaar, {len(N) - len(goed)} fouten", '```']
    for a in ([], x, ['ruw'], x + ['ruw']) if x else ([], ['ruw']): r = subprocess.run([PY, '-W', 'ignore', '-m', 'bench.vugraph', 'tel', W, 'nieuw', *a], cwd='robot', env=omgeving(), capture_output=True, text=True); t.append(r.stdout + (r.stderr[-1500:] if r.returncode else ''))
    return t + ['```']
def meting(d, m):
    """soort 'meting': python -m bench.<variant> meet A B MAP K DEEL, schrijft regels met een i naar MAP/meting.w*.jsonl; 'tel' vat ze samen"""
    p = indeling()[1]; os.makedirs(W, exist_ok=True); schrijf(lees(f'{BRON}/bod.jsonl'), f'{W}/bod.w0.jsonl')
    if O['basis']: schrijf(lees(f"{BRON}/{glob.escape(O['basis'])}.jsonl"), f'{W}/oud.w0.jsonl')
    Q = [subprocess.Popen([PY, '-W', 'ignore', '-m', 'bench.' + O['variant'], 'meet', str(A), str(B), W, str(m * p), str(d * p + j)], cwd='robot', env=omgeving()) for j in range(p)]
    if any([q.wait() for q in Q]): print('een proces stopte')
    D = lees(f'{W}/meting.w*.jsonl'); print(len(D), 'regels'); schrijf(D, f'deel{d}.jsonl')
def telmeting(N, goed):
    schrijf(N, f'{W}/meting.w0.jsonl'); r = subprocess.run([PY, '-W', 'ignore', '-m', 'bench.' + O['variant'], 'tel', W], cwd='robot', env=omgeving(), capture_output=True, text=True)
    return [f"**{O['als']}** (meting), {A} tot {B}: {len(goed)} klaar, {len(N) - len(goed)} fouten", '```', r.stdout + (r.stderr[-1500:] if r.returncode else ''), '```']
def telpoort(N, goed, speelbaar):
    n = sum(len(r['y']) for r in goed); t = f"**{O['als']}** (leergegevens poort), spellen {A} tot {B}: {len(goed)} van {len(speelbaar)} klaar, {len(N) - len(goed)} fouten"
    return [t, '', f"{n} beslissingen; Vkaart kiest anders bij {sum(sum(r['a']) for r in goed) / max(n, 1):.1%}; {sum(r['t'] for r in goed) / max(len(goed), 1):.0f} s per spel"]
def tel():
    N = lees('deel*.jsonl'); os.makedirs(W, exist_ok=True); schrijf(N, f'{W}/nieuw.w0.jsonl'); bod = lees(f'{BRON}/bod.jsonl'); schrijf(bod, f'{W}/bod.w0.jsonl')
    speelbaar = list(range(A, B)) if VG else [i for i in range(A, B) if i in bod and any(c not in ('PASS', 'X', 'XX') for c in bod[i].get('calls', [])) and (not O.get('alleen') or (O['alleen'] == 'SA') == ([c for c in bod[i]['calls'] if c not in ('PASS', 'X', 'XX')][-1][1] == 'N'))]; goed = [r for r in N.values() if 'fout' not in r]
    t = telmeting(N, goed) if MT else telvugraph(N, goed) if VG else telpoort(N, goed, speelbaar) if POORT else [f"**{O['als']}**, spellen {A} tot {B}: {len(goed)} van {len(speelbaar)} klaar, {len(N) - len(goed)} fouten"]
    def verg(*a): r = subprocess.run([PY, '-W', 'ignore', '-m', 'bench.speel', 'tel', W, *a], cwd='robot', env=omgeving(), capture_output=True, text=True); return r.stdout if r.returncode == 0 else r.stdout + r.stderr[-1500:]
    if not POORT and not VG and not MT: t += ['```', verg('nieuw')]
    if O['basis'] and not POORT and not VG and not MT:
        o = lees(f"{BRON}/{glob.escape(O['basis'])}.jsonl"); schrijf(o, f'{W}/oud.w0.jsonl'); t.append(verg('nieuw', 'oud'))
        v = [(r['i'], k) for r in goed for k in ('RB', 'BR') if r.get(k + 'v') != 52]; t.append(f'andere kaarten dan {O["basis"]} aan {len(v)} van {2 * len(goed)} tafels: {v[:40]}')
    t += [] if POORT or VG or MT else ['```']; t = '\n'.join(t); print(t); open(os.environ.get('GITHUB_STEP_SUMMARY', os.devnull), 'a').write(t + '\n')
    uit = os.path.join('prive', 'spellen', O['naar']); f = f"{uit}/{O['als']}.jsonl"
    if (O['als'], O['naar']) != (O['basis'], O['map']): D = {**lees(glob.escape(f)), **{r['i']: r for r in goed}}; os.makedirs(uit, exist_ok=True); schrijf(D, f)
    n = os.environ.get('GITHUB_RUN_ID', '0'); os.makedirs('prive/uitslagen', exist_ok=True); open(f'prive/uitslagen/{n}.md', 'w').write(json.dumps(O) + '\n\n' + t + '\n')
    g = lambda *a, **k: subprocess.run(['git', '-C', 'prive', '-c', 'user.name=bridge-robot', '-c', 'user.email=41898282+github-actions[bot]@users.noreply.github.com', *a], **k)
    g('add', 'spellen', 'uitslagen', check=True); g('commit', '-qm', f"{O['als']} {A}-{B} (run {n})")
    for _ in range(5):
        if g('push', '-q').returncode == 0: break
        g('pull', '-q', '--rebase', check=True)
    else: sys.exit('bewaren in bridge-robot-data lukte niet')
    if len(goed) < .8 * len(speelbaar): sys.exit('te weinig spellen klaar')
if __name__ == '__main__': {'plan': plan, 'speel': lambda: (meting if MT else vugraph if VG else poort if POORT else speel)(int(sys.argv[2]), int(sys.argv[3])), 'tel': tel}[sys.argv[1]]()
