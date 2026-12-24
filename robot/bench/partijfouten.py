"""Leesbaar verslag van elke beslissing die in echte wedstrijden een slag kostte: python -m bench.partijfouten MAP VARIANT.. > bestand.txt
Alle handen liggen hier open; 'kost' is double dummy. Een fout is dus vaak pech: kijk of de speler het kon weten."""
import sys
from bench.ddverlies import losses
from bench.fouten import hand
from bench.speel import lees, bieding
from robot.player import Board, SEATS, CARDS, O, imps
from robot.table import deal
m, *V = sys.argv[1:]; G = bieding(m); R = O._rdd_play(); n = 0
for v in V:
    for i, r in sorted(lees(m, v).items()):
        if 'RB' not in r: continue
        g = G[i]; B = Board(SEATS[i % 4], g['vul'], g['calls']); h = deal(i); H = {SEATS[k]: [CARDS[c] for c in x] for k, x in enumerate(h)}; du = R.PARTNER[B.dec]; sc = int(imps(B.pts[r['RB'][0]] - B.pts[r['BR'][0]])); kop = f"\n######## {v} spel {i}: {B.level}{B.strain}{'x' * B.dbl} door {B.dec}, kwetsbaar {B.vul}, gever {B.dealer}, bieding {' '.join(B.calls)}; uitslag robot {sc:+d} IMP (leider: robot {r['RB'][0]}, Ben {r['BR'][0]} slagen)\n" + '\n'.join(f"  {x}{' leider' if x == B.dec else ' dummy' if x == du else ''}: {hand(H[x])}" for x in SEATS); uit = []
        for k in ('RB', 'BR'):
            c = [r[k][1][j:j + 2] for j in range(0, 104, 2)]
            for p, w, x in losses(B, h, c):
                if not x: continue
                dek = w in (B.dec, du); robot = dek == (k == 'RB'); se = R.history_seats(c[:p], R.LHO[B.dec], B.trump)[0] if p else []; n += robot
                uit.append(f"  -- tafel {'robot leider' if k == 'RB' else 'robot tegenspel'}: {'ROBOT' if robot else 'Ben'} ({w}, {'leider' if dek else 'uitkomst' if p == 0 else 'tegen'}) speelt {c[p]} als kaart {p}, kost {x} slag. Daarvoor: " + ' | '.join(' '.join(f'{a}{b}' for a, b in zip(se[j:j + 4], c[j:min(j + 4, p)])) for j in range(0, p, 4)) + '. Daarna: ' + ' '.join(c[p + 1:p + 9]))
        if uit: print(kop); print('\n'.join(uit))
print('\nrobotfouten:', n)
