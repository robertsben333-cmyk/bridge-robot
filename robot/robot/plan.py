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
    def __init__(s, player, speling=.05): super().__init__(player); s.speling = speling
    def waarde(s, B, lay, w, hist, kaarten, U):
        """waarde per kaart (codes) voor de leider; U (14,) nut per aantal slagen van de leider"""
        from .player import CI
        s.B, s.lay, s.U, s.nop = B, lay, U, 0; s.own = np.zeros((len(lay), 52), np.int8); s.klein = np.where(np.arange(52) % 13 >= KLEIN, np.arange(52) // 13 * 13 + KLEIN, np.arange(52))
        for i, d in enumerate(lay):
            for x, h in d.items(): s.own[i, [CI[c] for c in h]] = B.rel(x)
        return np.array([float(w @ U[s.speel([list(hist) + [c] for _ in lay], w)]) for c in kaarten])
    def speel(s, H, w):
        """slagen van de leider per verdeling als het plan tot het eind gevolgd wordt"""
        from .player import CI
        uit = np.zeros(len(H), int); A = list(range(len(H)))
        while A:
            q = len(H[A[0]]); rem = 13 - q // 4; st = {i: s.stand(H[i]) for i in A}; V = dict(zip(A, s.los(np.array(A), [H[i] for i in A]))); G = {}
            for i in A: G.setdefault((st[i], tuple(int(c) if s.own[i, c] in (0, 2) else int(s.klein[c]) for c in H[i])), []).append(i)
            door, tegen, leider = [], [], []
            for ((mv, won), _), g in G.items():
                if len(g) == 1 or q >= 48:
                    for i in g: m = max(V[i].values()); uit[i] = won + (m if mv % 2 == 0 else rem - m)
                else: (leider if mv % 2 == 0 else tegen).append((mv, won, g)); door += g
            for mv in {m for m, _, _ in tegen}:                         # elke tegenstander kent zijn hand; wij rekenen op goed tegenspel
                g = [i for m, _, x in tegen if m == mv for i in x]; P = s.kaartkans(s.own[g], [H[i] for i in g], mv)
                for i, p in zip(g, P): m = max(V[i].values()); H[i].append(max((CI[c] for c, v in V[i].items() if v == m), key=lambda c: p[c]))
            for mv in {m for m, _, _ in leider}:
                L = [(won, g) for m, won, g in leider if m == mv]; e = [g[0] for _, g in L]; P = s.kaartkans(s.own[e], [H[i] for i in e], mv)
                for (won, g), p in zip(L, P):
                    ks = sorted(set.intersection(*(set(V[i]) for i in g))); T = np.array([[won + V[i][c] for c in ks] for i in g]); v = w[g] @ (s.U[T] + .02 * T) / w[g].sum(); b = [CI[c] for c, x in zip(ks, v) if x >= v.max() - s.speling]; c = max(b, key=lambda c: p[c])
                    for i in g: H[i].append(c)
            A = door
        return uit
