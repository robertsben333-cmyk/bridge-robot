"""Leesbaar verslag van de duurste beslissingen: python -m bench.fouten MAP VARIANT [N] [ROL] > bestand.txt"""
import sys
import numpy as np
from bench.bank import laad
from bench.speel import lees
from robot.table import deal
from robot.player import Board, SEATS, CARDS, SU, RK, O
def hand(h, weg=()): return ' '.join(f'{s}:' + (''.join(c[1] for c in h if c[0] == s and c not in weg) or '-') for s in SU)
def main(map_, v, n=60, rol=None):
    D = laad(map_, v); G = lees(map_, 'basis'); R = O._rdd_play(); X = [(r['imp'], r['verlies'], i, r) for i, x in D.items() for r in x['rows'] if r['verlies'] > 0 and (not rol or r['rol'] == rol)]
    X.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]['p']))
    for imp, ver, i, r in X[:int(n)]:
        g = G[i]; B = Board(SEATS[i % 4], g['vul'], g['calls']); s = g['BB'][1]; pl = [s[j:j + 2] for j in range(0, 104, 2)][:r['p']]; H = {SEATS[k]: [CARDS[c] for c in x] for k, x in enumerate(deal(i))}; se, win, mv = R.history_seats(pl, R.LHO[B.dec], B.trump) if pl else ([], [], R.LHO[B.dec])
        print(f"\n=== spel {i} kaart {r['p']} | {r['rol']} {mv} aan zet | {B.level}{B.strain}{'x' * B.dbl} door {B.dec}, kwetsbaar {B.vul}, gever {B.dealer} | bieding {' '.join(B.calls)}")
        for x in SEATS: print(f"  {x}{' (leider)' if x == B.dec else ' (dummy)' if x == R.PARTNER[B.dec] else ''} nog: {hand(H[x], pl)}   | begin: {hand(H[x])}")
        print('  gespeeld:', ' | '.join(' '.join(f'{a}{c}' for a, c in zip(se[j:j + 4], pl[j:j + 4])) for j in range(0, len(pl), 4)))
        print(f"  gekozen {r['c']} kost {ver} slag, {imp} IMP; Ben speelde {r['ben']} (kost {r['vben']}); echte slagen leider per kaart: {r['echt']}")
        if r['reps'] and r['DD'] is not None and r['w'] is not None:
            w = r['w']; T = r['T'].astype(float); T /= T.sum(-1, keepdims=True); need = B.need
            print('  eigen schatting (dd slagen leider / vkaart slagen / kans contract dd):', ', '.join(f"{c}: {float(d @ w):.2f}/{float(np.einsum('nt,t,n', t, np.arange(14.), w)):.2f}/{float((d >= need) @ w):.2f}" for c, d, t in zip(r['reps'], r['DD'].astype(float), T)))
if __name__ == '__main__': main(*sys.argv[1:])
