"""Hoeveel is er bij de uitkomst nog te winnen? Draait op GitHub (soort 'meting', variant 'uitplafond').
  python -m bench.uitplafond meet A B MAP K DEEL     en     python -m bench.uitplafond tel MAP
Per spel het verlies dat de robot zelf verwacht (hij weet niet hoe het zit) naast het echte verlies met alle handen open. Zijn die gelijk, dan
kloppen zijn verdelingen en is dat verlies niet te vermijden; 'bewust' is wat hij double dummy opgeeft voor Vkaart en afspraken."""
import json, os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np
from bench.speel import bieding, lees
def meet(a, b, m, K, d):
    import torch; from bench import varianten as V; from robot.player import Board, SEATS, CARDS, FP, dds; from robot.table import deal
    torch.set_num_threads(1); a, b, K, d = map(int, (a, b, K, d)); P = V.speler('n2,nlead=200'); G = bieding(m)
    with open(f'{m}/meting.w{d}.jsonl', 'w') as o:
        for i in range(a + d, b, K):
            g = G.get(i)
            if not g or 'calls' not in g or all(c in ('PASS', 'X', 'XX') for c in g['calls']): continue
            try:
                B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); h = deal(i); H = {SEATS[x]: [CARDS[c] for c in h[x]] for x in range(4)}; l = P.R.LHO[B.dec]; P.pool = {}; P.gen.manual_seed(i); P.rng = np.random.default_rng(i); w = []; f0 = P.value
                def vang(B_, T, dd, w_, *x, **k): w.append(w_); return f0(B_, T, dd, w_, *x, **k)
                P.value = vang; c, info = P.lead(B, H[l]); P.value = f0; w = w[0]; DD = info['DD'].astype(float); r = dds.solve([FP._position(P.R, H, B.dec, B.strain, B.trump, [])])[0]; k = next(j for j, x in enumerate(info['reps']) if any(c in q['cards'] and x in q['cards'] for q in info['options'])); u = DD @ w
                x = dict(i=i, sa=B.strain == 'N', c=c, verwacht=float((DD[k] - DD.min(0)) @ w), bewust=float(u[k] - u.min()), echt=max(r.values()) - r[c])
            except Exception as e: x = dict(i=i, fout=repr(e)[:300])
            o.write(json.dumps(x) + '\n'); o.flush()
def tel(m):
    X = [x for x in lees(m, 'meting').values() if 'fout' not in x]
    for n, f in (('alles', lambda x: 1), ('sans', lambda x: x['sa']), ('troef', lambda x: not x['sa'])):
        a = np.array([[x[k] for k in ('verwacht', 'bewust', 'echt')] for x in X if f(x)], float); d = a[:, 2] - a[:, 0]; print(f"{n:6s} {len(a)} spellen  verwacht verlies {a[:, 0].mean():.3f}  waarvan bewust {a[:, 1].mean():.3f}  echt {a[:, 2].mean():.3f}  verschil {d.mean():+.3f} (se {d.std(ddof=1) / len(a) ** .5:.3f})")
if __name__ == '__main__': {'meet': meet, 'tel': tel}[sys.argv[1]](*sys.argv[2:])
