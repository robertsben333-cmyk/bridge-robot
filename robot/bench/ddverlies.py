"""DD-verlies per kaart in gespeelde wedstrijden: python -m bench.ddverlies uitslagen/*.jsonl
Wie geeft waar slagen weg (uitkomst, leider, tegenspel), Ben tegen robot. Alleen meten: hier liggen alle handen open."""
import json, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot.player import Board, SEATS, CI, imps, O, FP, dds
from robot.table import deal, CARDS
def losses(B, hands, cards):
    """[(p, zetel, verlies)] en de DD-slagen voor de leider voor elke kaart"""
    R = O._rdd_play(); H = {SEATS[i]: [CARDS[c] for c in hands[i]] for i in range(4)}; seats = R.history_seats(cards, R.LHO[B.dec], B.trump)[0]
    r = dds.solve([FP._position(R, H, B.dec, B.strain, B.trump, cards[:p]) for p in range(52)])
    return [(p, seats[p], max(x.values()) - x[cards[p]]) for p, x in enumerate(r)]
def main(files):
    A = collections.defaultdict(list); T = collections.defaultdict(list)
    for f in files:
        for l in open(f):
            g = json.loads(l)
            if 'fout' in g: continue
            h = deal(g['i']); d = SEATS[g['i'] % 4]; B = Board(d, g['vul'], g['calls'])
            for k in ('BB', 'RB', 'BR'):
                if k not in g: continue
                s = g[k][1]; c = [s[i:i + 2] for i in range(0, 104, 2)]; v = collections.Counter(); t = collections.Counter()
                for p, w, x in losses(B, h, c):
                    side = w in (B.dec, SEATS[(B.di + 2) % 4]); who = ('robot' if k == ('RB' if side else 'BR') else 'ben'); role = 'leider' if side else ('uitkomst' if p == 0 else 'tegenspel'); v[role, who] += x; t[role, who, 'sl1' if p < 4 else 'sl2-4' if p < 16 else 'sl5-8' if p < 32 else 'sl9+'] += x
                for role in ('leider', 'uitkomst', 'tegenspel'):
                    who = 'robot' if k == ('RB' if role == 'leider' else 'BR') else 'ben'; A[role, who].append(v[role, who]); 
                    for z in ('sl1', 'sl2-4', 'sl5-8', 'sl9+'): T[role, who, z].append(t[role, who, z])
    for k, x in sorted(A.items()): print(f'{k[0]:10s} {k[1]:6s} {np.mean(x):.3f} slagen per spel (se {np.std(x)/len(x)**.5:.3f}, n {len(x)})  ' + '  '.join(f'{z} {np.mean(T[(*k, z)]):.3f}' for z in ('sl1', 'sl2-4', 'sl5-8', 'sl9+')))
if __name__ == '__main__': main(sys.argv[1:])
