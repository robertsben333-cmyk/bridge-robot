"""Een plan spelen in plaats van een losse kaart (de robot als leider).

Double dummy ziet na deze kaart alle handen en raadt dus elke tweezijdige vrouw goed: nu snijden, straks snijden en eerst tellen lijken even veel
waard. Hier niet. Elke kandidaat wordt tot het eind uitgespeeld op dezelfde verdelingen, met een vaste speelwijze die alleen kijkt naar wat de leider
op dat moment echt weet: verdelingen die er voor hem nog hetzelfde uitzien krijgen dezelfde kaart. Dat is een compleet plan ('zie ik dit, dan doe
ik dat'); de waarde van de kaart is de waarde van haar plan.

  leider       de kaart die gemiddeld over zijn groep verdelingen het beste is (double dummy); bij bijna gelijk wat mensen spelen (HandNet)
  tegenstander wat double dummy niets kost, daarbinnen wat HandNet voor die hand het waarschijnlijkst vindt
Kleintjes (9 en lager) van tegenstanders gelden als dezelfde waarneming, anders lijkt de leider te veel te leren. Een groep die nog maar uit een
verdeling bestaat, rekent double dummy af."""
import numpy as np
from .vooruit import Vooruit, KLEIN
class Plan(Vooruit):
    def __init__(s, player, speling=.05, vers=0): super().__init__(player); s.speling, s.vers = speling, vers; s.rng = np.random.default_rng(7)
    def waarde(s, B, lay, w, hist, kaarten, U):
        """waarde per kaart (codes) voor de leider; U (14,) nut per aantal slagen van de leider"""
        from .player import CI
        s.B, s.lay, s.U, s.nop = B, lay, U, 0; s.own = np.zeros((len(lay), 52), np.int8); s.klein = np.where(np.arange(52) % 13 >= KLEIN, np.arange(52) // 13 * 13 + KLEIN, np.arange(52))
        for i, d in enumerate(lay):
            for x, h in d.items(): s.own[i, [CI[c] for c in h]] = B.rel(x)
        return np.array([float(w @ U[s.speel([list(hist) + [c] for _ in lay], w)]) for c in kaarten])
    def trek(s, i, h, n):
        """n verse verdelingen die passen bij wat de leider na historie h weet (eigen twee handen, gespeelde kaarten, renonces)"""
        from .player import CARDS, SEATS
        rel = [s.B.rel(x) for x in s.p.R.history_seats([CARDS[c] for c in h], s.p.R.LHO[s.B.dec], s.B.trump)[0]]; g = {1: [], 3: []}; ren = {1: set(), 3: set()}
        for k, (c, x) in enumerate(zip(h, rel)):
            if x in g: g[x].append(c); led = h[k // 4 * 4] // 13; ren[x] |= {led} if c // 13 != led else set()
        vast = set(h); o = s.own[i]; hid = [c for c in range(52) if o[c] in (1, 3) and c not in vast]; a = [c for c in hid if c // 13 in ren[3]]; b = [c for c in hid if c // 13 in ren[1]]; vrij = [c for c in hid if c // 13 not in ren[1] | ren[3]]; k = 13 - len(g[1]) - len(a); uit = []
        for _ in range(n):
            p = [vrij[j] for j in s.rng.permutation(len(vrij))]; w, e = g[1] + a + p[:k], g[3] + b + p[k:]; d = dict(s.lay[i])
            for x, y in ((1, w), (3, e)): d[SEATS[(s.B.di + x) % 4]] = [CARDS[c] for c in sorted(y)]
            uit.append(d)
        return uit
    def speel(s, H, w):
        """slagen van de leider per verdeling als het plan tot het eind gevolgd wordt"""
        from .player import CI
        uit = np.zeros(len(H), int); A = list(range(len(H)))
        while A:
            q = len(H[A[0]]); rem = 13 - q // 4; st = {i: s.stand(H[i]) for i in A}; V = dict(zip(A, s.los(np.array(A), [H[i] for i in A]))); G = {}
            for i in A: G.setdefault((st[i], tuple(int(c) if s.own[i, c] in (0, 2) else int(s.klein[c]) for c in H[i])), []).append(i)
            door, tegen, leider = [], [], []
            for ((mv, won), _), g in G.items():
                if (len(g) == 1 and not s.vers) or q >= 48:
                    for i in g: m = max(V[i].values()); uit[i] = won + (m if mv % 2 == 0 else rem - m)
                else: (leider if mv % 2 == 0 else tegen).append((mv, won, g)); door += g
            for mv in {m for m, _, _ in tegen}:                         # elke tegenstander kent zijn hand; wij rekenen op goed tegenspel
                g = [i for m, _, x in tegen if m == mv for i in x]; P = s.kaartkans(s.own[g], [H[i] for i in g], mv)
                for i, p in zip(g, P): m = max(V[i].values()); H[i].append(max((CI[c] for c, v in V[i].items() if v == m), key=lambda c: p[c]))
            for mv in {m for m, _, _ in leider}:
                L = [(won, g) for m, won, g in leider if m == mv]; e = [g[0] for _, g in L]; P = s.kaartkans(s.own[e], [H[i] for i in e], mv)
                extra = {}
                if s.vers:
                    n0 = len(s.lay); ids, hs = [], []
                    for z, (won, g) in enumerate(L):
                        if len(g) < s.vers and len({c for i in g for c in V[i]}) > 1:
                            d = s.trek(g[0], H[g[0]], s.vers - len(g)); extra[z] = range(len(ids), len(ids) + len(d)); ids += range(len(s.lay), len(s.lay) + len(d)); hs += [H[g[0]]] * len(d); s.lay = s.lay + d
                    VX = s.los(ids, hs) if ids else []; s.lay = s.lay[:n0]
                for z, ((won, g), p) in enumerate(zip(L, P)):
                    vx = [VX[k] for k in extra.get(z, ())]
                    ks = sorted(set.intersection(*(set(V[i]) for i in g))); T = np.array([[won + V[i][c] for c in ks] for i in g]); v = w[g] @ (s.U[T] + .02 * T) / w[g].sum();
                    if vx: X = np.array([[won + d[c] for c in ks] for d in vx]); v = (len(g) * v + (s.U[X] + .02 * X).sum(0)) / (len(g) + len(vx))
                    b = [CI[c] for c, x in zip(ks, v) if x >= v.max() - s.speling]; c = max(b, key=lambda c: p[c])
                    for i in g: H[i].append(c)
            A = door
        return uit
