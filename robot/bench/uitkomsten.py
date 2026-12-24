"""Bank van uitkomsten op veel nieuwe spellen: python -m bench.uitkomsten VARIANT A B MAP [K]   |   tel MAP VARIANT
Alleen de bieding is nodig (python -m bench.speel bod A B MAP). Maat: slagen en IMP's double dummy verlies op het echte spel."""
import glob, os, pickle, sys, time, zlib
import numpy as np
from bench.speel import lees
from bench.stem import util, imps
def werk(v, a, b, m, k, K, P):
    from robot.player import Board, SEATS, CARDS, FP, dds; from robot.table import deal
    G = {**lees(m, 'bod'), **lees(m, 'basis')}; R = P.R; f = open(os.path.join(m, f'uitk_{v}.w{k}.pkl'), 'ab'); cap = {}; u0 = P.utility; klaar = set(laad(m, v))
    def ut(B, T, w): cap.setdefault('T', T); cap['w'] = w; return u0(B, T, w)
    P.utility = ut
    for i in range(a + k, b, K):
        g = G.get(i)
        if i in klaar or not g or 'calls' not in g or all(c in ('PASS', 'X', 'XX') for c in g['calls']): continue
        h = deal(i); H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); l = R.LHO[B.dec]; r = dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, [])])[0]; P.pool = {}; cap.clear(); P.gen.manual_seed(zlib.crc32(str(i).encode())); P.rng = np.random.default_rng(i); t = time.time(); c, info = P.lead(B, H[l])
        pickle.dump(dict(i=i, c=c, reps=info['reps'], T=cap['T'].astype(np.float16), w=cap['w'], DD=info['DD'], echt={x: 13 - y for x, y in r.items()}, hum={y: o['human'] for o in info['options'] for y in o['cards']}, pts=B.pts, need=B.need, strain=B.strain, lvl=B.level, t=time.time() - t), f); f.flush()
def laad(m, v):
    D = {}
    for g in glob.glob(os.path.join(m, f'uitk_{v}.w*.pkl')):
        with open(g, 'rb') as h:
            while 1:
                try: x = pickle.load(h); D[x['i']] = x
                except (EOFError, pickle.UnpicklingError): break
    return D
def tel(m, v):
    Q = []
    for x in laad(m, v).values():
        T = x['T'].astype(float); T /= T.sum(-1, keepdims=True); w = x['w']; dd = np.clip(x['DD'].astype(int), 0, 13); reps = [c if c in x['echt'] else None for c in x['reps']]; e = np.array([x['echt'][c] for c in reps]); b = min(x['echt'].values()); hum = np.log(np.clip([x['hum'].get(c, 1e-3) for c in reps], 2e-3, 1))
        Q.append(dict(trk=e - b, imp=np.abs(imps(x['pts'][b] - x['pts'][e])).astype(float), vk=-util(T, w, x['pts']), du=-util(np.eye(14)[dd], w, x['pts']), vt=-(T @ np.arange(14.)) @ w, dt=-(dd @ w), hum=hum, nt=x['strain'] == 'N', t=x['t']))
    for naam, G in (('alles', Q), ('SA', [q for q in Q if q['nt']]), ('kleur', [q for q in Q if not q['nt']])):
        n = len(G); ev = lambda f: np.array([(q['trk'][k], q['imp'][k]) for q in G for k in [int(np.argmax(f(q)))]], float); nu = lambda q: (q['vk'] + q['du']) / 2 + .2 * q['hum']; base = ev(nu); print(f'\n{naam} {n} spellen, {np.mean([q["t"] for q in G]):.1f} s; willekeurig {np.mean([q["trk"].mean() for q in G]):.3f}')
        F = {'nu': nu}
        for a in (0, .5, 1):
            for h in (0, .1, .2, .4, .8):
                for sl in (0, .5, 2): F[f'dd {a} mens {h} slag {sl}'] = lambda q, a=a, h=h, sl=sl: (1 - a) * q['vk'] + a * q['du'] + h * q['hum'] + sl * ((1 - a) * q['vt'] + a * q['dt'])
        F['mens'] = lambda q: q['hum']; X = {k: ev(f) for k, f in F.items()}
        for k in sorted(X, key=lambda k: X[k][:, 0].mean())[:14] + ['nu', 'mens']: d = X[k] - base; se = d.std(0) / n ** .5; print(f'  {k:24s} {X[k][:, 0].mean():.3f} sl {X[k][:, 1].mean():.3f} imp | t.o.v. nu {d[:, 0].mean():+.3f} ({se[0]:.3f}) sl {d[:, 1].mean():+.3f} ({se[1]:.3f}) imp')
if __name__ == '__main__':
    x = sys.argv[1:]
    if x[0] == 'tel': tel(*x[1:])
    else:
        K = int(x[4]) if len(x) > 4 else 7; m = os.path.abspath(x[3]); os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
        import gc, torch; torch.set_num_threads(1); torch.set_num_interop_threads(1); from bench import varianten; P = varianten.speler(x[0]); varianten.warm(P); gc.collect(); gc.freeze(); Q = []
        for k in range(K):
            pid = os.fork()
            if not pid:
                rc = 1
                try: from rdd import msolver; msolver._pool = None; werk(x[0], int(x[1]), int(x[2]), m, k, K, P); rc = 0
                except BaseException: import traceback; traceback.print_exc()
                finally: sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
            Q.append(pid)
        print([os.waitstatus_to_exitcode(os.waitpid(q, 0)[1]) for q in Q]); tel(m, x[0])
