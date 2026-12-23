"""Verborgen handen wegen volgens Bayes: P(handen) ~ P(bieding | hand) x P(gespeelde kaarten | hand).

HandNet trekt de verdelingen (snel en bijna goed); Weger rekent voor elke trekking uit hoe waarschijnlijk zij werkelijk is:
  bieding  het systeem waarin geboden is (bieding.py; Ben kiest altijd zijn hoogste kans)
  kaarten  wat een speler met die hand gespeeld zou hebben (HandNets kaartkeuze), met voor de kleintjes de afspraak van die
           speler (afspraken.py)
Het gewicht is die kans gedeeld door de trekkans van HandNet. Zo telt niets dubbel, en een ander systeem of een andere
signaalafspraak is een ander onderdeel in plaats van een nieuw netwerk."""
import numpy as np, torch
from . import handnet as HN
from .bieding import Biednet
MIX = {'uit': .55, 'tegen': .75, 'leider': .9}                       # aandeel van Bens eigen net in de voorspelling van Bens kaart (bench/uit/kaart, 150 spellen)
def vaste_kaart(own, played, q, r, x):
    """Ben denkt niet na als zijn kaarten in de gevraagde kleur aansluiten (QJ, 432; geteld in het volle spel): de leider speelt
    dan de hoogste, een tegenspeler en de dummy de laagste (game.py, get_possible_cards). x: log-kans volgens de netten."""
    c = played[q]; z = c // 13 * 13; M = own[:, z:z + 13] == r; M[:, [y - z for y in played[:q] if y // 13 == c // 13]] = False
    n = M.sum(1); hi = M.argmax(1); lo = 12 - M[:, ::-1].argmax(1); dicht = (n >= 2) & (lo - hi == n - 1)
    return np.where(dicht, 0. if r == 2 else np.where((hi if r == 0 else lo) == c % 13, np.log(.995), np.log(.005)), x)
class Weger:
    def __init__(s, player, macht=4.0, vloer=.01, temp=1.0, kben=0, rij=0): s.kben, s.rij = kben, rij; s.kn = None; s.p, s.macht, s.vloer, s.temp, s.net, s.key = player, macht, vloer, temp, Biednet(), None
    def reset(s, B):
        if s.key != B.uid: s.key, s.mb, s.mk, s.mn = B.uid, {}, {}, {}
    def bod(s, B, own, zetels):
        """own (n,52) zetels t.o.v. de leider; zetels: rel. zetels die verborgen zijn"""
        s.reset(B); out = np.zeros(len(own)); v = (B.vul in ('NS', 'both'), B.vul in ('EW', 'both')); d = 'NESW'.index(B.dealer)
        for r in zetels:
            H = own == r; ks = [(r, h.tobytes()) for h in H]; nw = {k: i for i, k in enumerate(ks) if k not in s.mb}
            if nw:
                for k, x in zip(nw, s.net.logp(B.calls, d, v, (B.di + r) % 4, H[list(nw.values())], *((1.5, .03) if (B.di + r) % 4 in B.mensen else (s.macht, s.vloer)))): s.mb[k] = float(x)
            out += [s.mb[k] for k in ks]
        return out
    def kaart(s, B, own, played, seats, zetels):
        """som van log-kansen (HandNets kaartkeuze) van de kaarten die de verborgen zetels kozen; de leider kiest ook voor de dummy"""
        s.reset(B); out = np.zeros(len(own)); R = {}; plek = []
        for q, (c, w) in enumerate(zip(played, seats)):
            r = (w - B.di) % 4; b = 0 if r == 2 else r
            if b not in zetels: continue
            H = own == b; ks = [(q, h.tobytes()) for h in H]; plek.append((ks, r))
            for i, k in enumerate(ks):
                if k not in s.mk and k not in R: R[k] = (i, q, r, b, c)
        if R:
            V = list(R.values()); n = len(V); o = own[[x[0] for x in V]].astype(np.int8); P = np.array([x[1] for x in V]); pl = np.full((n, 52), -1, np.int8); leg = np.zeros((n, 52), bool)
            for i, (_, q, r, _, _) in enumerate(V):
                pl[i, :q] = played[:q]; h = o[i] == r; h[played[:q]] = False
                if q % 4: k = played[q // 4 * 4] // 13; x = h[k * 13:k * 13 + 13]; 
                if q % 4 and x.any(): leg[i, k * 13:k * 13 + 13] = x
                else: leg[i] = h
            hn = s.p.hn; tok = np.empty((n, HN.ML), np.int32); m = np.zeros((n, 52), np.int8); cnt = np.zeros((n, 4), np.int64); HN.features(o, pl, np.repeat(B.auc[None], n, 0), np.repeat(B.meta[None], n, 0), P, np.array([x[3] for x in V]), tok, m, cnt); L = int((tok != HN.NTOK - 1).sum(1).max()); T = tok[:, :L]
            if B.system == 'ben' and getattr(hn, 'dom', 0): T = np.concatenate([T, np.full((n, 1), HN.NTOK, np.int32)], 1)
            with torch.inference_mode(), torch.autocast('cpu', dtype=s.p.dt): lg = hn.pol(hn.enc(torch.from_numpy(T))).float()
            lg = torch.log_softmax((lg / s.temp).masked_fill(~torch.from_numpy(leg), -1e4), 1).numpy()
            for i, (k, x) in enumerate(R.items()):
                c = x[4]; u = float(lg[i, c]) if leg[i, c] else -60.0; z = c // 13 * 13; g = u if c % 13 < 7 or u < -50 else float(np.logaddexp.reduce(lg[i, z + 7:z + 13][leg[i, z + 7:z + 13]])); s.mk[k] = (u, g)
        ben = {b for b in zetels if s.kben == 2 or (s.kben == 1 and (b == 0 or 0 not in zetels))} if B.system == 'ben' else set(); N = {b: s.netten(B, own, played, b, sorted({ks[0][0] for ks, r in plek if (0 if r == 2 else r) == b})) for b in ben}
        for ks, r in plek:
            q = ks[0][0]; b = 0 if r == 2 else r
            if b in ben:                                               # Bens eigen net op de klasse (7 en lager samen), HandNet binnen de klasse
                a = MIX['uit' if q == 0 else 'leider' if b == 0 else 'tegen']; mk = np.array([s.mk[k] for k in ks]); x = np.log(np.maximum(a * N[b][q] + (1 - a) * np.exp(mk[:, 1]), np.exp(-6.0))) + np.maximum(mk[:, 0] - mk[:, 1], -4.0)
                if s.rij and q % 4 and played[q] // 13 == played[q // 4 * 4] // 13: x = vaste_kaart(own, played, q, r, x)
                out += np.where(mk[:, 0] < -50, -60.0, x)
            else: out += [max(s.mk[k][0], -6.0) if s.mk[k][0] > -50 else -60.0 for k in ks]
        return out
    def netten(s, B, own, played, b, Q):
        """{plek: kans (n) volgens Bens speelnetten op de klasse van de gespeelde kaart} voor de verborgen zetel b (0: ook wat de leider uit de dummy speelt)"""
        from .benkaarten import Kaartnet, c32
        if s.kn is None: s.kn = Kaartnet()
        H = own == b; U, ix, inv = np.unique(H, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); nw = [j for j in range(len(U)) if any((q, U[j].tobytes()) not in s.mn for q in Q)]
        if nw:
            h = np.nonzero(U[nw])[1].reshape(-1, 13); du = np.nonzero(own[0] == 2)[0]
            for r, o, pub in ([(b, h, du)] + ([(2, du, h)] if b == 0 else [])):
                s.kn.logp(r, o, played, B.level, B.strain, pub, lead=(B.calls, 'NESW'.index(B.dealer), B.vul) if r == 1 else None)
                for q, P in s.kn.P.items():
                    x = np.broadcast_to(P[:, c32(np.array([played[q]]))[0]], (len(nw),))
                    for j, y in zip(nw, x): s.mn[q, U[j].tobytes()] = float(y)
        return {q: np.array([s.mn[q, u.tobytes()] for u in U])[inv] for q in Q}
