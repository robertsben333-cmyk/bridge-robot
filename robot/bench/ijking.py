"""Hoeveel slagen geven spelers weg, en hoeveel verwacht HandNet dat? Per rol, voor Ben (n4-spellen) en voor de experts (vugraph, oefenhelft).
  python -m bench.ijking meet MAP K DEEL AANTAL     python -m bench.ijking tel MAP"""
import glob, json, os, sys
import numpy as np
if sys.argv[1] == 'tel':
    D = [json.loads(l) for f in glob.glob(f'{sys.argv[2]}/ijk.*.jsonl') for l in open(f)]
    for w in ('ben', 'mens'):
        for rol in ('leider', 'tegen'):
            q = np.array([r[rol] for r in D if r['wie'] == w]); print(f'{w:4s} {rol:6s} {len(q)} tafels: echt {q[:, 0].mean():.3f} ({q[:, 0].std() / len(q) ** .5:.3f}), net verwacht {q[:, 1].mean():.3f}, deel {q[:, 0].sum() / q[:, 1].sum():.2f}')
    sys.exit()
m, K, d, N = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
import torch; torch.set_num_threads(1)
from bench import varianten; from bench.speel import bieding, lees
from robot import feil as FE; from robot.player import Board, SEATS, SU, CARDS, CI, FP, dds; from robot.table import deal
P = varianten.speler('n5'); uit = open(f'{m}/ijk.{d}.jsonl', 'w')
def doe(wie, B, H, pl, rollen):
    du = P.R.PARTNER[B.dec]; se = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[0]; own = np.zeros((1, 52), np.int8); r = dict(wie=wie, leider=[0., 0.], tegen=[0., 0.])
    for x, k in H.items(): own[0, [CI[c] for c in k]] = B.rel(x)
    ps = [p for p in range(1, min(48, len(pl))) if ('leider' if se[p] in (B.dec, du) else 'tegen') in rollen]
    for p, y in zip(ps, dds.solve([FP._position(P.R, H, B.dec, B.strain, B.trump, pl[:p]) for p in ps])):
        top = max(y.values())
        if top == min(y.values()): continue
        q = FE.antwoord(P, B, own, [CI[c] for c in pl[:p]], B.rel(se[p]), wie == 'ben')[0]; u = r['leider' if se[p] in (B.dec, du) else 'tegen']; u[0] += top - y[pl[p]]; u[1] += float(sum(q[CI[c]] * (top - z) for c, z in y.items()))
    return r
G, O = bieding(m), lees(m, 'oud')
for i in range(3100 + d, 3100 + N, K):
    g, r = G.get(i), O.get(i)
    if not g or not r or 'RB' not in r or 'BR' not in r: continue
    H = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}
    for naam, rol in (('RB', 'tegen'), ('BR', 'leider')):
        k = r[naam][1]; z = doe('ben', Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'), H, [k[j:j + 2] for j in range(0, len(k), 2)], (rol,)); z2 = z if rol == 'tegen' else {**z2, 'leider': z['leider']}
    print(json.dumps(z2), file=uit, flush=True)
for n, l in enumerate(open(f'{m}/tafels.jsonl')):
    if n >= min(879, N) or n % K != d: continue
    t = json.loads(l); k = t['kaarten']; print(json.dumps(doe('mens', Board(t['dealer'], t['vul'], t['calls'], 'IMPs', 'mens'), {z: [SU[j] + y for j, s in enumerate(x.split('.')) for y in s] for z, x in zip(SEATS, t['deal'][2:].split(' '))}, [k[j:j + 2] for j in range(0, len(k), 2)], ('leider', 'tegen'))), file=uit, flush=True)
