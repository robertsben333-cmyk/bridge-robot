"""How many tricks does every contract take on a board, on average over the hidden cards?
python slagen.py BOARDS.txt PART PARTS OUT.jsonl
For each side its own 26 cards stay, the other two hands are dealt again K times and solved double dummy. Per declarer and strain: the counts of 0-13
tricks as a short text, 'j12k28' = 9 tricks 12 times and 10 tricks 28 times. dd = the tricks on the real layout. Boards are those of match.py (deal)."""
import json, os, sys, numpy as np
from endplay.types import Deal, Denom, Player; from endplay.dds import calc_all_tables
K = int(os.environ.get('K', 60)); R = 'AKQJT98765432'; PL = (Player.north, Player.east, Player.south, Player.west); DE = (Denom.spades, Denom.hearts, Denom.diamonds, Denom.clubs, Denom.nt)
def deal(k): r = np.random.default_rng([k, 77]); return np.argsort(np.argsort(r.random(52))) // 13
def pbn(own): return 'N:' + ' '.join('.'.join(''.join(R[c] for c in range(13) if own[13 * x + c] == p) for x in range(4)) for p in range(4))
def tables(L):
    out = np.zeros((len(L), 4, 5), int)
    for s in range(0, len(L), 40):
        for j, t in enumerate(calc_all_tables([Deal(pbn(o)) for o in L[s:s + 40]])):
            for p in range(4):
                for x in range(5): out[s + j, p, x] = int(t[DE[x], PL[p]])
    return out
def spread(own, g):
    L = []
    for sd in (0, 1):
        hid = np.flatnonzero(own % 2 != sd)
        for _ in range(K): o = own.copy(); o[hid] = np.repeat([1 - sd, 3 - sd], 13)[g.permutation(26)]; L.append(o)
    t = tables(L + [own]); txt = lambda v: ''.join(f'{chr(97 + i)}{q}' for i, q in enumerate(np.bincount(v, minlength=14)) if q)
    return [[txt(t[(p % 2) * K:(p % 2 + 1) * K, p, x]) for x in range(5)] for p in range(4)], [''.join(chr(97 + i) for i in r) for r in t[-1]]
if __name__ == '__main__':
    N = [int(x) for x in open(sys.argv[1]).read().split()][int(sys.argv[2])::int(sys.argv[3])]
    with open(sys.argv[4], 'w') as f:
        for k in N: own = deal(k); t, dd = spread(own, np.random.default_rng([k, 5])); f.write(json.dumps(dict(n=k, h=pbn(own)[2:], t=t, dd=dd)) + '\n'); f.flush()
