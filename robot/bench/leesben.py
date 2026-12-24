"""Leest de leider de verborgen handen goed tegen Ben, per fase en per soort contract? Draait op GitHub (soort 'meting', variant 'leesben', basis: partijen tegen Ben).
  python -m bench.leesben meet A B MAP K DEEL     en     python -m bench.leesben tel MAP
Per weging de log-kans op de echte handen min die van HandNet zelf (nats, met de normering uit M trekkingen), en per ontbrekende A, H, V of B
de kans die de robot de linkertegenstander geeft naast waar de kaart echt zat. 'nu' is hoe hij nu speelt: bieding en kaarten beide met macht 1."""
import json, os, sys, traceback
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['RDD_MSOLVER_THREADS'] = '1'
import numpy as np
from bench.speel import bieding, lees
M, PLY = 384, (1, 4, 8, 12, 16, 20, 24, 32)
WEGING = {'HandNet': (0, 0, 0), 'nu': (1, 1, 1), 'kaart .5': (1, .5, .5), 'kaart .75': (1, .75, .75), 'kaart 1.25': (1, 1.25, 1.25), 'bod .5': (.5, 1, 1), 'bod 1.5': (1.5, 1, 1), 'uitkomst .5': (1, .5, 1), 'uitkomst 1.5': (1, 1.5, 1), 'vervolg .5': (1, 1, .5), 'vervolg 1.5': (1, 1, 1.5)}      # macht van bod, uitkomst, vervolg
def soort(l, s): return 'slem' if l >= 6 else 'manche' if l >= {'N': 3, 'S': 4, 'H': 4}.get(s, 5) else 'deel'
def meet(a, b, m, K, d):
    import torch; torch.set_num_threads(1); torch.set_grad_enabled(False); a, b, K, d = map(int, (a, b, K, d)); assert b <= 20000, 'toetsspellen'
    from bench import varianten; from robot.player import Board, SEATS, CARDS, CI, HN; from robot.table import deal; P = varianten.speler('n2'); G = bieding(m); D = lees(m, 'oud'); g = torch.Generator()
    with open(f'{m}/meting.w{d}.jsonl', 'w') as f:
        for i in range(a + d, b, K):
            if 'RB' not in D.get(i, {}): continue
            try:
                B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls'], 'IMPs', 'ben'); h0 = deal(i); H = {SEATS[x]: [CARDS[c] for c in h0[x]] for x in range(4)}; pl = [D[i]['RB'][1][j:j + 2] for j in range(0, 104, 2)]; V, du = B.dec, P.R.PARTNER[B.dec]; hv = {V: H[V], du: H[du]}; echt = np.zeros((1, 52), np.int8); rows = []
                for z, x in H.items(): echt[0, [CI[c] for c in x]] = B.rel(z)
                for p in PLY:
                    hist = pl[:p]; pc = [CI[c] for c in hist]; ps = [SEATS.index(x) for x in P.R.history_seats(hist, P.R.LHO[B.dec], B.trump)[0]]; g.manual_seed(i * 100 + p); h, k, cnt, kn = P.look(B, hv, hist, V); new, q = HN.sample(P.hn, h, k, cnt, M, g); q = q.numpy().astype(float)
                    for c, r in kn.items(): new[:, c] = r
                    lp = float(P.logp(h, k, cnt, echt)[0]); rz = [1, 3]; w = P.wie(B, V); u = {}; los = [CI[s + r] for s in 'SHDC' for r in 'AKQJ' if s + r not in pl[:p] and s + r not in H[V] + H[du]]
                    def deel(o): A = P.wg.kaart(B, o, pc[:1], ps[:1], rz); return np.stack([P.wg.bod(B, o, rz), A, P.wg.kaart(B, o, pc, ps, rz) - A + (P.lz.corr(B, o, pc, ps, w) if w else 0)])
                    X, Y = deel(new), deel(echt)[:, 0]
                    for naam, e in WEGING.items():
                        e = np.array(e, float); x, y = (e @ X - q, e @ Y - lp) if e.any() else (np.zeros(M), 0.); z = np.exp(x - x.max())
                        u[naam] = [round(float(y - np.log(z.mean()) - x.max()), 3), round(float(z.sum() ** 2 / (z * z).sum() / M), 3), [round(float((new[:, c] == 1) @ z / z.sum()), 3) for c in los]]
                    rows.append([p, u, [int(echt[0, c] == 1) for c in los]])
                r = dict(i=i, sa=B.strain == 'N', soort=soort(B.level, B.strain), rows=rows)
            except Exception as e: r = dict(i=i, fout=repr(e)[:300], tb=traceback.format_exc()[-800:])
            f.write(json.dumps(r) + '\n'); f.flush()
def tel(m):
    A = list(lees(m, 'meting').values()); F = [r for r in A if 'fout' in r]; A = [r for r in A if 'fout' not in r]; print(len(A), 'spellen,', len(F), 'fouten', F[0]['tb'] if F else '')
    for sa in (True, False):
        for so in ('deel', 'manche', 'slem'):
            Y = [r for r in A if r['sa'] == sa and r['soort'] == so]
            if len(Y) < 30: continue
            print('SANS' if sa else 'TROEF', so, len(Y), 'spellen: nats boven HandNet per kaartnummer; daarna Brier van de honneurs')
            Z = {n: np.array([[x[1][n][0] for x in r['rows']] for r in Y]) for n in WEGING}
            for n in WEGING:
                v = Z[n]; t = (v - Z['nu'])[:, 1:6].mean(1); br = np.mean([(a - b) ** 2 for r in Y for x in r['rows'][1:6] for a, b in zip(x[1][n][2], x[2])]); print(f"  {n:13s}", ' '.join(f'{z:+.2f}' for z in v.mean(0)), f" slag 2-6 tegen nu {t.mean():+.3f} (se {t.std(ddof=1) / len(t) ** .5:.3f})  Brier {br:.4f}  ess {np.mean([x[1][n][1] for r in Y for x in r['rows'][1:6]]):.2f}")
        q = np.array([(a, b) for r in A if r['sa'] == sa for x in r['rows'][1:6] for a, b in zip(x[1]['nu'][2], x[2])]); print('  ijking honneurs, slag 2-6: gezegde kans links -> echt (aantal):', '  '.join(f'{q[k, 0].mean():.2f}->{q[k, 1].mean():.2f} ({k.sum()})' for lo in np.arange(0, 1, .1) for k in [(q[:, 0] >= lo) & (q[:, 0] < lo + .1 + (lo > .85))] if k.sum()))
if __name__ == '__main__': {'meet': meet, 'tel': tel}[sys.argv[1]](*sys.argv[2:])
