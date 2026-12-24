"""toets robot/benkaarten.py: python -m bench.toetskaart  (eerst bench/uit/kaart/export.py in WSL voor kaartnet_ben.npz)
1 batch == losse kandidaten, 2 de ware hand scoort boven willekeurige handen met dezelfde gespeelde kaarten, 3 snelheid op een kern."""
import glob, json, time, numpy as np, torch
torch.set_num_threads(1)
from robot.player import Board, SEATS
from robot.table import deal
from robot.benkaarten import Kaartnet
K = Kaartnet(); CARDS = [s + r for s in 'SHDC' for r in 'AKQJT98765432']; CI = {c: i for i, c in enumerate(CARDS)}
G = [json.loads(l) for f in sorted(glob.glob('bench/uit/basis.w*.jsonl')) for l in open(f)][::5][:25]; rng = np.random.default_rng(1); gap = []; rk = []; tt = []
for g in G:
    i = g['i']; B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); h = deal(i); pl = [CI[g['BB'][1][j:j + 2]] for j in range(0, 104, 2)]; rh = {B.rel(SEATS[x]): h[x] for x in range(4)}
    lead = (B.calls, i % 4, B.vul); n = 20 if len(G) else 0; cut = 36
    for rel in (1, 3, 0):                                                          # kandidaten voor een tegenspeler (uitkomer, rechts) en voor de leider
        seen = set(rh[2]) | set(pl[:cut]); mine = [c for c in pl[:cut] if c in rh[rel]]; free = [c for c in range(52) if c not in seen and c not in rh[rel]]
        # kandidaten: eigen gespeelde kaarten + willekeurige rest uit wat onbekend is (zijn eigen resterende kaarten + die van de andere verborgen hand)
        pool = [c for c in range(52) if c not in rh[2] and c not in mine]; cands = [np.array(mine + list(rng.choice(pool, 13 - len(mine), replace=False))) for _ in range(n - 1)]; C = np.stack([np.array(rh[rel])] + cands)
        pub = rh[2] if rel != 2 else rh[0]; t0 = time.time(); lp = K.logp(rel, C, pl[:cut], B.level, B.strain, pub, lead=lead if rel == 1 else None); tt.append(time.time() - t0)
        one = K.logp(rel, C[3], pl[:cut], B.level, B.strain, pub, lead=lead if rel == 1 else None); assert np.abs(one[0] - lp[3]).max() < 1e-4, 'batch != los'
        s = lp.sum(1); gap.append(s[0] - s[1:].mean()); rk.append((s[1:] < s[0]).mean())
print(f'ware hand: log-kans {np.mean(gap):+.2f} boven het gemiddelde van willekeurige handen; hoger dan {100 * np.mean(rk):.0f}% van de kandidaten ({len(gap)} gevallen)')
assert np.mean(gap) > 0 and np.mean(rk) > .6
# snelheid: 400 kandidaten, 6 eigen kaarten (na 7 slagen, stoel leider)
g = G[0]; i = g['i']; B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); h = deal(i); pl = [CI[g['BB'][1][j:j + 2]] for j in range(0, 104, 2)]; rh = {B.rel(SEATS[x]): h[x] for x in range(4)}
C = np.stack([np.array(rh[3])] * 400); best = []
for r in range(3): t0 = time.time(); lp = K.logp(3, C, pl[:28], B.level, B.strain, rh[2]); best.append(time.time() - t0)
print('400 kandidaten x', lp.shape[1], 'kaarten, 1 kern:', f'{min(best):.2f} s'); print('goed')
