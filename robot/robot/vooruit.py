"""Vooruitkijken zonder vals te spelen: een antwoord op 'strategy fusion'.

Double dummy doet alsof wij na deze kaart alle handen zien. Hier niet: na elke kandidaat spelen de anderen wat HandNet voor hun
hand verwacht, wij zien alleen die kaarten, en op onze volgende beurt kiezen wij EEN kaart voor alle verdelingen die er dan nog
hetzelfde uitzien. Pas daarna rekent double dummy verder. diepte = aantal eigen beslissingen dat zo eerlijk gaat.

Kleintjes (9 en lager) van een kleur gelden als dezelfde waarneming; elke verdeling speelt haar eigen kleintje."""
import numpy as np, torch
from . import handnet as HN
KLEIN = 5
class Vooruit:
    def __init__(s, player, diepte=1, breed=3, drempel=.03): s.p, s.diepte, s.breed, s.drempel = player, diepte, breed, drempel
    def kaartkans(s, own, hist, mv):
        """(m,52) kans per legale kaart voor zetel mv (t.o.v. de leider; dummy: de leider beslist)"""
        B, m, q = s.B, len(own), len(hist[0]); pl = np.full((m, 52), -1, np.int8); pl[:, :q] = hist; leg = own == mv; ix = np.arange(m)[:, None]; leg[ix, np.array(hist)] = False
        if q % 4:
            led = np.array([h[q // 4 * 4] // 13 for h in hist]); su = np.arange(52)[None] // 13 == led[:, None]; has = (leg & su).any(1); leg = np.where(has[:, None], leg & su, leg)
        hn = s.p.hn; tok = np.empty((m, HN.ML), np.int32); mk = np.zeros((m, 52), np.int8); cnt = np.zeros((m, 4), np.int64); HN.features(own, pl, np.repeat(B.auc[None], m, 0), np.repeat(B.meta[None], m, 0), np.full(m, q), np.full(m, 0 if mv == 2 else mv), tok, mk, cnt); L = int((tok != HN.NTOK - 1).sum(1).max()); T = tok[:, :L]
        if B.system == 'ben' and getattr(hn, 'dom', 0): T = np.concatenate([T, np.full((m, 1), HN.NTOK, np.int32)], 1)
        with torch.inference_mode(), torch.autocast('cpu', dtype=s.p.dt): lg = hn.pol(hn.enc(torch.from_numpy(T))).float()
        return torch.softmax(lg.masked_fill(~torch.from_numpy(leg), -1e4), 1).numpy() * leg
    def stand(s, h):
        """(rel. zetel aan zet, slagen van de leider)"""
        from .player import CARDS
        _, win, mv = s.p.R.history_seats([CARDS[c] for c in h], s.p.R.LHO[s.B.dec], s.B.trump); return s.B.rel(mv), sum(s.B.rel(x) % 2 == 0 for x in win)
    def los(s, ids, hist):
        from .player import CARDS, FP, dds
        s.nop += len(ids); return dds.solve([FP._position(s.p.R, s.lay[i], s.B.dec, s.B.strain, s.B.trump, [CARDS[c] for c in h]) for i, h in zip(ids, hist)])
    def knoop(s, ids, W, hist, diepte):
        """verwachte waarde (voor onze kant) van verdelingen ids met massa W na de historie per verdeling"""
        st = [s.stand(h) for h in hist]; mvs = {x[0] for x in st}
        if len(mvs) > 1: return sum(s.knoop(ids[k], W[k], [hist[j] for j in np.where(k)[0]], diepte) for k in (np.array([x[0] == v for x in st]) for v in mvs))
        mv = st[0][0]; won = np.array([x[1] for x in st]); q = len(hist[0]); rem = 13 - q // 4
        if q >= 48: V = s.los(ids, hist); return float(sum(w * s.U[int(o + (max(r.values()) if mv % 2 == 0 else rem - max(r.values())))] for w, r, o in zip(W, V, won)))
        if mv in s.wij:
            V = s.los(ids, hist); ks = sorted(set().union(*V)); T = np.array([[o + (r[c] if mv % 2 == 0 else rem - r[c]) if c in r else np.nan for c in ks] for r, o in zip(V, won)]); u = np.where(np.isnan(T), -1e3, s.U[np.nan_to_num(T).astype(int)]); tot = W @ u
            if diepte <= 1 or (u == u[:, :1]).all(): return float(tot.max())
            from .player import CI
            j = [k for k in np.argsort(-tot) if tot[k] > tot.max() - .4 * W.sum()]; keus = []; bovengrens = W @ u.max(1)
            if bovengrens - tot.max() < .02 * W.sum(): return float(tot.max())
            gezien = []
            for k in j:                                                    # kaarten met in elke verdeling dezelfde waarde zijn gelijk
                if not any((u[:, k] == u[:, g]).all() for g in gezien): gezien.append(k)
            return max(s.knoop(ids, W, [h + [CI[ks[k]]] for h in hist], diepte - 1) for k in gezien[:s.breed])
        P = s.kaartkans(s.own[ids], hist, mv); tot = 0.0; kl = np.where(np.arange(52) % 13 >= KLEIN, np.arange(52) // 13 * 13 + KLEIN, np.arange(52)); los = []
        for c in np.unique(kl[P.sum(0) > 1e-4]):
            Pc = P * (kl == c); m = Pc.sum(1) * W; k = m > 1e-4 * W.sum()
            if not k.any(): continue
            kk = Pc.argmax(1); i = np.where(k)[0]; h = [hist[j] + [int(kk[j])] for j in i]
            if m.sum() < s.drempel * s.tot: los.append((ids[i], m[i], h)); continue
            tot += s.knoop(ids[i], m[i], h, diepte)
        for a, b, h in los: tot += s.klaar(a, b, h)
        return tot
    def klaar(s, ids, W, hist):
        st = [s.stand(h) for h in hist]; q = len(hist[0]); rem = 13 - q // 4; V = s.los(ids, hist); return float(sum(w * s.U[int(o + (max(r.values()) if mv % 2 == 0 else rem - max(r.values())))] for w, r, (mv, o) in zip(W, V, st)))
    def waarde(s, B, lay, w, hist, viewer, kaarten, U):
        """waarde per kaart (codes) voor onze kant; U (14,) nut voor onze kant per aantal slagen van de leider"""
        from .player import CI
        s.B, s.lay, s.U, s.nop, s.tot = B, lay, U, 0, float(w.sum()); s.own = np.zeros((len(lay), 52), np.int8); r = B.rel(viewer); s.wij = {0, 2} if r == 0 else {r}
        for i, d in enumerate(lay):
            for x, h in d.items(): s.own[i, [CI[c] for c in h]] = B.rel(x)
        return np.array([s.knoop(np.arange(len(lay)), w.copy(), [list(hist) + [c]] * len(lay), s.diepte) for c in kaarten])
