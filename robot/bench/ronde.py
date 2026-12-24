"""Snelle ronde voor een nieuw idee: 25 spellen beslissen.

  python -m bench.ronde VARIANT START [BASIS] [MAP] [K]     bijvoorbeeld: python -m bench.ronde nu,lok=1 3025

25 spellen vanaf START naspelen op de bewaarde spellen van BASIS. Nul of lager: weg. Erboven: erin, en door met het volgende idee.
Met DOOR=1 komen er 75 andere spellen bij die dan alleen beslissen (vanaf +0.15): alleen voor een twijfelgeval dat de robot trager of
ingewikkelder maakt. Na ongeveer vier aangenomen ideeën de hele robot tegen de oudere versie op andere spellen, want er zit geluk bij.
Neem voor elk idee een andere START, zodat de robot niet op dezelfde handen wordt afgesteld. De voorraad is LO..HI; na HI gaat het
verder bij LO. Spellen 20000 en hoger blijven voor de eindtoets."""
import os, subprocess, sys
import numpy as np
LO, HI, EERST, REST, GRENS = 3000, 3200, 25, 75, .15
def stukken(start, n):
    """aaneengesloten stukken [a,b) van samen n spellen vanaf start, rondlopend door LO..HI"""
    out = []; a = LO + (start - LO) % (HI - LO)
    while n: b = min(a + n, HI); out.append((a, b)); n -= b - a; a = LO
    return out
def verschil(m, v, basis, st):
    from bench.speel import bieding, lees
    from robot.player import Board, SEATS, imps
    A, B, G = lees(m, v), lees(m, basis), bieding(m); y = []; fout = 0; mist = 0
    for a, b in st:
        for i in range(a, b):
            g = G.get(i)
            if not g or 'calls' not in g or all(c in ('PASS', 'X', 'XX') for c in g['calls']): continue       # rondpas
            if 'RB' not in A.get(i, {}) or 'RB' not in B.get(i, {}): fout += 'fout' in A.get(i, {}); mist += 1; continue
            p = Board(SEATS[i % 4], g['vul'], g['calls']).pts; q = lambda r: int(imps(p[r['RB'][0]] - p[r['BR'][0]])); y.append(q(A[i]) - q(B[i]))
    y = np.array(y, float); se = y.std(ddof=1) / len(y) ** .5 if len(y) > 1 else float('nan')
    print(f'  {len(y)} spellen: {y.mean() if len(y) else float("nan"):+.2f} IMP per spel (se {se:.2f}), {int((y != 0).sum())} spellen anders, {mist} ontbreken, {fout} fouten', flush=True)
    return y
def ronde(v, start, basis='nu', m='bench/uit', K=7):
    if v == basis: sys.exit('variant en basis zijn gelijk')
    if start < LO or start >= HI: sys.exit(f'START moet tussen {LO} en {HI - 1} liggen')
    alles = stukken(start, EERST + REST); een = stukken(start, EERST); twee = stukken(een[-1][1], REST)
    assert sum(b - a for a, b in een + twee) == sum(b - a for a, b in alles)
    def speel(st):
        for a, b in st: subprocess.run([sys.executable, '-W', 'ignore', '-m', 'bench.speel', v, str(a), str(b), m, str(K), basis], check=True)
    print(f'{v} tegen {basis}, eerste {EERST} spellen {een}', flush=True); speel(een); y = verschil(m, v, basis, een)
    if len(y) < .8 * EERST: print('  te weinig spellen klaar: geen oordeel'); return None
    if y.mean() <= 0: print('  WEG na de eerste ronde'); return False
    if os.environ.get('DOOR') != '1': print('  ERIN na de eerste ronde'); return True
    print(f'  door naar {REST} andere spellen {twee}', flush=True); speel(twee); z = verschil(m, v, basis, twee)
    if len(z) < .8 * REST: print('  te weinig spellen klaar: geen oordeel'); return None
    goed = z.mean() >= GRENS; print('  HOUDEN' if goed else '  WEG na de tweede ronde'); return goed
if __name__ == '__main__':
    x = sys.argv[1:]; ronde(x[0], int(x[1]), *(x[2:4]), **({'K': int(x[4])} if len(x) > 4 else {}))
