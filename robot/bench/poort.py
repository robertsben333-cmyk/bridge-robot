"""Leergegevens en leren voor de poort (robot/poort.py): wanneer is Vkaart het rekenen waard?

  python -m bench.poort maak A B MAP [K]     vier robots spelen spel A..B; per beslissing kenmerken en wat Vkaart uitmaakte (MAP/poort.w*.jsonl)
  python -m bench.poort leer MAP             model leren, beoordeeld op spellen die het niet zag, en opslaan in robot/poort.pkl

Bedoeld voor spellen 3200-4200 (biedingen in 'bod'); 3000-3200 blijven voor de proef in de wedstrijd, 20000+ voor de eindtoets."""
import glob, json, os, pickle, sys, time, traceback
import numpy as np
def werk(P, a, b, m, k, K):
    from bench.speel import bieding; from robot.player import Board, SEATS, CARDS; from robot.table import Table, deal, VULS, VB
    G = bieding(m); uit = os.path.join(m, f'poort.w{k}.jsonl'); klaar = {json.loads(l)['i'] for f in glob.glob(os.path.join(m, 'poort.w*.jsonl')) for l in open(f) if l.endswith('}\n')}; T = Table(None, P)
    for i in range(a + k, b, K):
        g = G.get(i)
        if i in klaar or i >= 20000 or not g or 'calls' not in g or all(c in ('PASS', 'X', 'XX') for c in g['calls']): continue
        t = time.time(); r = dict(i=i, x=[], y=[], a=[], s=[])
        try:
            h = deal(i); T.sleutel = (i, 7); T.log = []; T.schoon(); B = Board(SEATS[i % 4], VULS[VB[i % 16]], g['calls'], 'IMPs', 'ben'); pl = []
            while len(pl) < 52: pl.append(T.beslis(B, h, pl))
            for p, _, _, f in T.log:
                if 'etiket' in f: x, y, z = f['etiket']; r['x'].append([round(q, 4) for q in x]); r['y'].append(round(y, 4)); r['a'].append(z); r['s'].append(f['seconds'])
        except Exception as e: r = dict(i=i, fout=repr(e)[:300], tb=traceback.format_exc()[-1200:])
        r['t'] = round(time.time() - t, 1)
        with open(uit, 'a') as o: o.write(json.dumps(r) + '\n')
def maak(a, b, m, K=7):
    os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'; import gc, torch; torch.set_num_threads(1); torch.set_num_interop_threads(1)
    from bench import varianten; P = varianten.speler('nu,kap=24,kapv=1,etiket=1'); varianten.warm(P); gc.collect(); gc.freeze(); Q = []
    for k in range(K):
        pid = os.fork()
        if not pid:
            rc = 1
            try: from rdd import msolver; msolver._pool = None; werk(P, a, b, m, k, K); rc = 0
            except BaseException: traceback.print_exc()
            finally: sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
        Q.append(pid)
    print([os.waitstatus_to_exitcode(os.waitpid(q, 0)[1]) for q in Q])
def tabellen(M):
    """HistGradientBoosting -> bomen als gewone tabellen (kenmerk, drempel, links, rechts, waarde); links -1 is een blad"""
    B = []
    for (t,) in M._predictors: n = t.nodes; b = n['is_leaf'].astype(bool); B.append((n['feature_idx'].astype(int).tolist(), n['num_threshold'].astype(float).tolist(), np.where(b, -1, n['left'].astype(int)).tolist(), np.where(b, -1, n['right'].astype(int)).tolist(), n['value'].astype(float).tolist()))
    return dict(basis=float(np.ravel(M._baseline_prediction)[0]), bomen=B)
def leer(m, uit=None):
    from sklearn.ensemble import HistGradientBoostingRegressor as H; from robot.poort import NAMEN, Poort
    R = [json.loads(l) for f in glob.glob(os.path.join(m, 'poort.w*.jsonl')) for l in open(f)]; fout = sum('fout' in r for r in R); R = [r for r in R if r.get('x')]
    X = np.array([x for r in R for x in r['x']], np.float32); y = np.array([v for r in R for v in r['y']]); a = np.array([v for r in R for v in r['a']]); sec = np.array([v for r in R for v in r['s']]); I = np.array([r['i'] for r in R for _ in r['x']]); n = len(R)
    print(f'{n} spellen, {fout} fouten, {len(y)} beslissingen; Vkaart kiest anders bij {a.mean():.1%}; te halen {y.sum() / n:.3f} IMP per spel volgens Vkaart zelf')
    nieuw = lambda: H(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1., loss='poisson'); _, rang = np.unique(I, return_inverse=True); vak = np.random.default_rng(0).permutation(n)[rang] % 5; v = np.zeros(len(y))
    for k in range(5): v[vak == k] = nieuw().fit(X[vak != k], y[vak != k]).predict(X[vak == k])
    print('  drempel  Vkaart aan  verlies IMP per spel (se)  gemist deel   tijd van deze beslissingen met Vkaart aan')
    for d in (.002, .003, .004, .005, .006, .008, .01, .015, .02):
        uitz = v < d; per = np.bincount(I, np.where(uitz, y, 0), max(I) + 1)[np.unique(I)]; print(f'  {d:.3f}    {1 - uitz.mean():6.1%}     {per.mean():.4f} ({per.std(ddof=1) / n ** .5:.4f})          {per.sum() / max(y.sum(), 1e-9):6.1%}      {sec[~uitz].sum() / sec.sum():.0%}')
    M = nieuw().fit(X, y); t = dict(tabellen(M), namen=NAMEN, n=len(y), exp=True); uit = uit or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'robot', 'poort.pkl')
    with open(uit, 'wb') as f: pickle.dump(t, f)
    P = Poort(uit); q = X[:: max(1, len(X) // 200)]; d = np.abs(np.array([P.winst(x) for x in q]) - M.predict(q)).max(); print('bewaard in', uit, '; grootste verschil met scikit-learn', f'{d:.1e}'); assert d < 1e-5
if __name__ == '__main__':
    x = sys.argv[1:]
    if x[0] == 'maak': maak(int(x[1]), int(x[2]), os.path.abspath(x[3]), int(x[4]) if len(x) > 4 else 7)
    else: leer(os.path.abspath(x[1]), *(x[2:3]))
