"""Waar gaat de rekentijd van een bord heen? Vier robots spelen de kaarten van een bewaard spel; elke stap telt alleen zijn eigen tijd.
  python -m bench.kosten meet VARIANT VAN TOT MAP DRADEN DEEL      python -m bench.kosten tel MAP"""
import glob, json, os, sys, time
def tel(m):
    D = [json.loads(l) for f in glob.glob(f'{m}/kosten.*.jsonl') for l in open(f)]; n = len(D)
    for naam, R in (('alles', D), ('sans', [r for r in D if r['sa']]), ('troef', [r for r in D if not r['sa']])):
        if not R: continue
        T = sum(r['t'] for r in R); K = {k for r in R for k in r['T']}; print(f'{naam}: {len(R)} borden, {T / len(R):.1f} s per bord op een kern')
        for k in sorted(K, key=lambda k: -sum(r['T'].get(k, 0) for r in R)): x = sum(r['T'].get(k, 0) for r in R); print(f"  {k:34s} {x / T:6.1%}  {x / len(R):6.2f} s  {sum(r['N'].get(k, 0) for r in R) / len(R):8.0f} aanroepen  {sum(r['Q'].get(k, 0) for r in R) / len(R):9.0f} rijen per bord")
if sys.argv[1] == 'tel': tel(sys.argv[2]); sys.exit()
v, a, b, m, k, d = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
import torch; torch.set_num_threads(1)
from bench import varianten; from bench.speel import bieding, lees
from robot import handnet as HN, weger as WG, bieding as BI, benkaarten as BK, player as PL
from robot.player import Board, SEATS, CARDS, SU; from robot.table import deal
from rdd import dds, fastplay as FP
P = varianten.speler(v); varianten.warm(P); T, N, Q, S = {}, {}, {}, []
def klok(o, f, naam, rijen=None):
    g = getattr(o, f)
    def w(*x, **y):
        t = time.perf_counter(); S.append(0.)
        try: return g(*x, **y)
        finally:
            e = time.perf_counter() - t; T[naam] = T.get(naam, 0) + e - S.pop(); N[naam] = N.get(naam, 0) + 1
            if rijen: Q[naam] = Q.get(naam, 0) + rijen(*x, **y)
            if S: S[-1] += e
    setattr(o, f, w)
L0 = lambda x, *_, **__: len(x); L1 = lambda _, x, *__, **___: len(x)
klok(dds, 'solve', 'oplosser open kaarten', L0)
klok(P.net.net, 'forward', 'waardenet (Vkaart 4)', L0)
klok(P.m0.net, 'forward', 'oud waardenet (v10.3)', L0)
klok(HN.HandNet, 'enc', 'handnet, rekenen', L1)
klok(HN, 'sample', 'handnet, handen trekken'); klok(HN, 'features', 'handnet, invoer', L0)
klok(BI.Biednet, 'net', 'biednet van BEN', L1); klok(BI.Biednet, 'kansen', 'biednet van BEN, invoer')
for f in ('speel', 'uitkomst', 'info'): klok(BK.Kaartnet, f, 'kaartnetten van BEN')
klok(BK.Kaartnet, 'logp', 'kaartnetten van BEN, invoer')
klok(WG.Weger, 'kaart', 'wegen, overig'); klok(WG.Weger, 'bod', 'wegen, overig'); klok(P.lz, 'corr', 'afspraken lezen')
klok(FP, 'deal_features', 'waardenet, invoer per verdeling'); klok(P.R, 'state_inputs', 'waardenet, invoer per kaart')
G = bieding(m); D = lees(m, 'oud'); uit = open(f'{m}/kosten.{d}.jsonl', 'w')
for i in range(a + d, b, k):
    g, r = G.get(i), D.get(i)
    if not g or not r or 'RB' not in r or not any(c not in ('PASS', 'X', 'XX') for c in g['calls']): continue
    try:
        B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); H = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; pl = [r['RB'][1][j:j + 2] for j in range(0, len(r['RB'][1]), 2)]
        du = P.R.PARTNER[B.dec]; se = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[0]; P.pool = {}; T.clear(); N.clear(); Q.clear(); t = time.perf_counter()
        for p in range(len(pl)):
            w = B.dec if se[p] in (B.dec, du) else se[p]
            if p: P.card(B, {w: H[w], du: H[du]}, pl[:p])
            else: P.lead(B, H[se[0]])
        t = time.perf_counter() - t; T['overig (Python)'] = t - sum(T.values()); print(json.dumps(dict(i=i, sa=B.strain == 'N', t=t, T=T, N=N, Q=Q)), file=uit, flush=True)
    except Exception as e: print(i, repr(e), flush=True)
