"""Rekenen op een feilbare tegenstander, een kaart diep.

Double dummy laat de volgende tegenstander altijd het beste antwoord geven. Hier antwoordt hij zoals een speelnet verwacht bij zijn hand in die
verdeling; na zijn kaart rekent double dummy verder. Alleen als de volgende speler een tegenstander is; anders verandert er niets."""
import numpy as np, torch
from . import handnet as HN
def antwoord(p, B, own, hist, mv, ben):
    """(n,52) kans per legale kaart voor rel. zetel mv na dezelfde kaarten hist; ben: HandNet als Ben of als gewoon veld"""
    n, q = len(own), len(hist); pl = np.full((n, 52), -1, np.int8); pl[:, :q] = hist; leg = own == mv; leg[:, hist] = False
    if q % 4: su = np.arange(52) // 13 == hist[q // 4 * 4] // 13; has = (leg & su).any(1); leg = np.where(has[:, None], leg & su, leg)
    hn = p.hn; tok = np.empty((n, HN.ML), np.int32); mk = np.zeros((n, 52), np.int8); cnt = np.zeros((n, 4), np.int64); HN.features(own, pl, np.repeat(B.auc[None], n, 0), np.repeat(B.meta[None], n, 0), np.full(n, q), np.full(n, 0 if mv == 2 else mv), tok, mk, cnt); T = tok[:, :int((tok != HN.NTOK - 1).sum(1).max())]
    if ben and getattr(hn, 'dom', 0): T = np.concatenate([T, np.full((n, 1), HN.NTOK, np.int32)], 1)
    with torch.inference_mode(), torch.autocast('cpu', dtype=p.dt): lg = hn.pol(hn.enc(torch.from_numpy(T))).float()
    return torch.softmax(lg.masked_fill(~torch.from_numpy(leg), -1e4), 1).numpy() * leg
def verdeling(p, B, lay, played, reps, wie):
    """-> E (kaarten, verdelingen, 14) bij het beste antwoord, en per naam in wie {naam: f(own, hist, mv) -> kansen} hetzelfde bij dat antwoord"""
    from .player import CI, CARDS, SEATS, FP, dds
    R = p.R; du = R.PARTNER[B.dec]; side = {B.dec, du}; n = len(lay); own = np.zeros((n, 52), np.int8)
    for i, d in enumerate(lay):
        for x, h in d.items(): own[i, [CI[c] for c in h]] = B.rel(x)
    zij = R.history_seats(played, R.LHO[B.dec], B.trump)[2] in side; got = dds.solve([FP._position(R, d, B.dec, B.strain, B.trump, played + [c]) for c in reps for d in lay]); E = np.zeros((len(reps), n, 14)); X = {k: np.zeros_like(E) for k in wie}
    for i, c in enumerate(reps):
        h2 = played + [c]; _, w2, mv = R.history_seats(h2, R.LHO[B.dec], B.trump); won = sum(x in side for x in w2); rem = 13 - len(w2); dek = mv in side; r = got[i * n:(i + 1) * n]; t = [{k: won + (v if dek else rem - v) for k, v in y.items()} for y in r]
        for j, y in enumerate(t): E[i, j, (max if dek else min)(y.values())] = 1
        for k, f in wie.items():
            if dek == zij: X[k][i] = E[i]; continue
            Q = f(own, [CI[x] for x in h2], B.rel(mv))
            for j, y in enumerate(t):
                for x, v in y.items(): X[k][i, j, v] += Q[j, CI[x]]
            X[k][i] /= np.maximum(X[k][i].sum(-1, keepdims=True), 1e-9)
    return E, X
def bijstellen(p, B, lay, w, played, reps, U, deel, most=48):
    """U per kaart (voor de leider), met in de helft die double dummy oordeelt voor een deel van de gevallen het antwoord van een gewoon spelersveld.
    deel: het net ziet drie tot vier keer zoveel fouten als er echt vallen (bench/ijking.py), dus .3 is eerlijk."""
    if len(reps) < 2: return U
    j = np.argsort(-w, kind='stable')[:most]; v = w[j] / w[j].sum(); E, X = verdeling(p, B, [lay[i] for i in j], played, reps, {'veld': lambda own, h, mv: antwoord(p, B, own, h, mv, 0)})
    o = lambda T: p.utility(B, T, v) + p.slag * ((T @ np.arange(14.)) @ v); return U + (o((1 - deel) * E + deel * X['veld']) - o(E)) / (1 + p.dd)
