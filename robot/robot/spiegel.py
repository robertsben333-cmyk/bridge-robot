"""Wat weten de tegenstanders van mijn hand? De leider kijkt door hun ogen.

Per verdeling die hij zelf nog mogelijk acht en per kaart die hij overweegt: hoe waarschijnlijk is de echte verdeling voor elke tegenspeler
nadat hij die kaart heeft gezien (HandNet vanuit zijn stoel). Tussen kaarten die evenveel waard zijn kiest de leider de kaart die hen het
minst vertelt. Alleen zijn eigen hand telt: de kaarten van de dummy liggen open."""
import numpy as np, torch, torch.nn.functional as Fn
from . import handnet as HN
def verraad(s, B, lay, w, played, kaarten, K=12):
    """per kaart de gemiddelde log-kans die de twee tegenspelers dan aan de echte verdeling geven (hoger = zij weten meer)"""
    from .player import CI
    j = np.argsort(-w, kind='stable')[:K]; v = w[j] / w[j].sum(); n = len(j); C = len(kaarten); p = len(played); N = 2 * n * C
    O1 = np.zeros((n, 52), np.int8)
    for i, k in enumerate(j):
        for x, h in lay[k].items(): O1[i, [CI[c] for c in h]] = B.rel(x)
    own = np.ascontiguousarray(np.tile(O1, (2 * C, 1))); pl = np.full((N, 52), -1, np.int8); pl[:, :p] = [CI[c] for c in played]; pl[:, p] = np.repeat([CI[c] for c in kaarten], 2 * n)
    zicht = np.tile(np.repeat(np.array([1, 3], np.int64), n), C); tok = np.empty((N, HN.ML), np.int32); m = np.zeros((N, 52), np.int8); cnt = np.zeros((N, 4), np.int64)
    HN.features(own, pl, np.ascontiguousarray(np.repeat(B.auc[None], N, 0)), np.ascontiguousarray(np.repeat(B.meta[None], N, 0)), np.full(N, p + 1, np.int64), zicht, tok, m, cnt)
    L = int((tok != HN.NTOK - 1).sum(1).max()); T = tok[:, :L]
    if B.system == 'ben' and getattr(s.hn, 'dom', 0): T = np.concatenate([T, np.full((N, 1), HN.NTOK, np.int32)], 1)
    with torch.inference_mode():
        h = s.hn.enc(torch.from_numpy(np.ascontiguousarray(T))); O, M = torch.from_numpy(own), torch.from_numpy(m); X, left = HN.running(O, M, torch.from_numpy(cnt)); lg, b, c = HN.hand_logits_hid(s.hn, h, X, left, M)
        q = torch.zeros(N).index_add_(0, b, Fn.log_softmax(lg, -1).gather(1, O[b, c].long()[:, None])[:, 0]).numpy().astype(float)
    return np.maximum(q, -60.).reshape(C, 2, n).mean(1) @ v
def lijn(s, B, hands, played, seats):
    """de kleur waaraan de leider bezig is: de laatste kleur die zijn kant voorspeelde, zolang de tegenstanders daarin nog kaarten hebben"""
    side = {B.dec, s.R.PARTNER[B.dec]}
    for q in range(len(played) // 4 * 4 - 4, -1, -4):
        if seats[q] in side: k = played[q][0]; samen = {c for h in hands.values() for c in h if c[0] == k} | {c for c in played if c[0] == k}; return k if len(samen) < 13 else None
