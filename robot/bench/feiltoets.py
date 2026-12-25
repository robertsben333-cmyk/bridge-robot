"""Hoeveel levert het hoogstens op om op fouten van de volgende tegenstander te rekenen (robot/feil.py)?
  python -m bench.feiltoets meet VARIANT VAN TOT MAP K DEEL     python -m bench.feiltoets tel MAP
Bij elke beslissing van een bewaard spel: de gewone keuze, en de keuze met feilbare antwoorden volgens Ben of volgens een gewoon veld.
Winst in IMP's, telkens na het antwoord double dummy verder:
  Het net ziet te veel fouten (ijking), daarom telt het voor deel l mee en het beste antwoord voor 1 - l. 'echt' gebruikt voor Ben l = .35 (0,375 van 1,09 slagen).
  houd   gekozen op de ene helft van de verdelingen, beoordeeld op de andere helft
  echt   beoordeeld op de echte handen; Ben is daar het model van bench.namaak (Bens eigen speelnetten), het veld is HandNet
Ook: hoeveel slagen de netten de tegenspelers zien weggeven, en hoeveel de echte Ben in dat spel weggaf (ijking).
Dezelfde andere kaart van dezelfde speler telt een keer per spel."""
import glob, json, os, sys, time
import numpy as np
if sys.argv[1] == 'tel':
    D = [json.loads(l) for f in glob.glob(f'{sys.argv[2]}/feil.*.jsonl') for l in open(f)]; n = len(D); print(f'{n} borden, {np.mean([r["t"] for r in D]):.0f} s per bord, {np.mean([r["n"] for r in D]):.1f} beslissingen per bord')
    for kies in D[0]['namen']:
        for rol in ('samen', 'leider', 'tegen'):
            q = [[x for x in r['rij'] if x['kies'] == kies and rol in ('samen', x['rol'])] for r in D]; s = f'kiest op {kies:4s} {rol:6s}: {np.mean([len(x) for x in q]):5.2f} andere kaarten per bord'
            for m in ('houd', 'echt', 'echt_vol', 'perfect'): v = np.array([sum(y[m] for y in x) for x in q]); s += f'  {m} {v.mean():+.3f} ({v.std(ddof=1) / n ** .5:.3f})'
            print(s)
    print('ijking, slagen die de tegenspelers per bord weggeven: ' + ', '.join(f'{k} {np.mean([r["ijk"][k] for r in D]):.3f} ({np.std([r["ijk"][k] for r in D], ddof=1) / n ** .5:.3f})' for k in D[0]['ijk']))
    sys.exit()
v, a, b, m, K, d = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
import torch; torch.set_num_threads(1)
from bench import varianten, namaak; from bench.speel import bieding, lees
from robot import feil as FE; from robot.player import Board, SEATS, CARDS, CI, FP, dds; from robot.table import deal
P = varianten.speler(v); varianten.warm(P); vang = []; k0 = P.kijk_deel
def kijk(B, lay, w, played, viewer, reps, U, DD, sign, info): vang.append((lay, w, list(reps), sign)); return k0(B, lay, w, played, viewer, reps, U, DD, sign, info)
P.kijk_deel = kijk; KEUS = (('ben', .35), ('ben', 1), ('veld', .2), ('veld', .5)); G = bieding(m); O = lees(m, 'oud'); uit = open(f'{m}/feil.{d}.jsonl', 'w')
for i in range(a + d, b, K):
    g, r = G.get(i), O.get(i)
    if not g or not r or 'RB' not in r or not any(c not in ('PASS', 'X', 'XX') for c in g['calls']): continue
    B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); H = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; pl = [r['RB'][1][j:j + 2] for j in range(0, len(r['RB'][1]), 2)]
    du = P.R.PARTNER[B.dec]; se = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[0]; P.pool = {}; rij = []; n = 0; gezien = set(); t = time.time()
    net = {'ben': lambda own, h, mv: FE.antwoord(P, B, own, h, mv, 1), 'veld': lambda own, h, mv: FE.antwoord(P, B, own, h, mv, 0)}
    def echt_ben(own, h, mv):
        l, z = namaak.kans(P, B, H, [CARDS[c] for c in h], B.seat(mv)); q = np.zeros((1, 52)); q[0, [CI[c] for c in l]] = z; return q
    for p in range(1, 47):
        vw = B.dec if se[p] in (B.dec, du) else se[p]; vang.clear(); q = int(np.random.SeedSequence([i, p]).generate_state(1)[0]); P.gen.manual_seed(q); P.rng = np.random.default_rng(q)
        _, info = P.card(B, {vw: H[vw], du: H[du]}, pl[:p])
        if not vang: continue
        lay, w, reps, sign = vang[-1]; n += 1; tot = {c: x['total'] for x in info['options'] for c in x['cards']}; basis = np.array([tot[c] for c in reps]); c0 = int(np.argmax(basis)); j = np.argsort(-w, kind='stable')[:48]; lay = [lay[x] for x in j]; w = w[j]; E, X = FE.verdeling(P, B, lay, pl[:p], reps, net)
        oord = lambda T, ix: P.utility(B, T[:, ix], w[ix] / w[ix].sum()) + P.slag * ((T[:, ix] @ np.arange(14.)) @ (w[ix] / w[ix].sum())); imp = lambda T, ix, c: float(sign * (lambda u: u[c] - u[c0])(P.utility(B, T[:, ix], w[ix] / w[ix].sum())))
        MX = {f'{k}{l}': (1 - l) * E + l * X[k] for k, l in KEUS}
        alle = np.arange(len(w)); hs = [alle[::2], alle[1::2]] if len(w) > 7 else []; Y = None; keuze = lambda T, ix: int(np.argmax(basis + sign * (oord(T, ix) - oord(E, ix)) / (1 + P.dd)))
        for kies in MX:
            c = keuze(MX[kies], alle); hc = [(keuze(MX[kies], hs[x]), hs[1 - x]) for x in (0, 1)] if hs else []; sleutel = (kies, vw, se[p], reps[c])
            if c == c0 or sleutel in gezien: continue
            gezien.add(sleutel)
            if Y is None: Y = FE.verdeling(P, B, [H], pl[:p], reps, {'ben': echt_ben, 'veld': net['veld']})
            e = lambda T: float(sign * (lambda u: u[c] - u[c0])(P.utility(B, T, np.ones(1))))
            rijhoud = float(np.mean([imp(MX['ben0.35'], ix, x) for x, ix in hc])) if hc else 0.; mix = .65 * Y[0] + .35 * Y[1]['ben']
            rij.append(dict(p=p, kies=kies, rol='leider' if sign > 0 else 'tegen', van=reps[c0], naar=reps[c], houd=rijhoud, echt=e(mix), echt_vol=e(Y[1]['ben']), perfect=e(Y[0])))
    ijk = dict(echt=0., namaak=0., ben=0., veld=0.)
    for p in range(1, 48):
        if se[p] in (B.dec, du): continue
        y = dds.solve([FP._position(P.R, H, B.dec, B.strain, B.trump, pl[:p])])[0]; top = max(y.values())
        if len(y) < 2 or top == min(y.values()): continue
        own = np.zeros((1, 52), np.int8); h = [CI[c] for c in pl[:p]]; mv = B.rel(se[p])
        for x, k in H.items(): own[0, [CI[c] for c in k]] = B.rel(x)
        ijk['echt'] += top - y[pl[p]]
        for k, q in (('namaak', echt_ben(own, h, mv)), ('ben', net['ben'](own, h, mv)), ('veld', net['veld'](own, h, mv))): ijk[k] += float(sum(q[0, CI[c]] * (top - z) for c, z in y.items()))
    print(json.dumps(dict(i=i, namen=[f'{k}{l}' for k, l in KEUS], ijk={k: float(x) for k, x in ijk.items()}, n=n, t=time.time() - t, rij=rij)), file=uit, flush=True)
