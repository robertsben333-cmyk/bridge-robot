"""Nagemaakte Ben: speelt kaarten uit precies het model waarmee de robot Ben leest (Bens speelnetten gemengd met HandNet).

Kost een fractie van een seconde per kaart en geen TensorFlow. In deze wereld klopt de lezing van de robot per definitie, dus
een verwacht verlies over veel verdelingen is hier eerlijk. Of de lezing zelf klopt, meet je op echte partijen (leesmaat)."""
import numpy as np, torch
from robot.player import Board, SEATS, CARDS, CI
from robot.weger import MIX
from robot.benkaarten import Kaartnet, c32
KN = None
def kans(P, B, H, played, mover):
    """(legale kaarten, kansen) voor de zetel mover (letter); H: {zetel: lijst kaarten} alle vier, elke zetel gebruikt alleen wat zij ziet"""
    global KN
    if KN is None: KN = Kaartnet()
    du = P.R.PARTNER[B.dec]; v = B.dec if mover == du else mover; p = len(played); zicht = {v: H[v]} if p == 0 else {v: H[v], du: H[du]}; left = [c for c in H[mover] if c not in played]
    if p % 4: left = [c for c in left if c[0] == played[p // 4 * 4][0]] or left
    if len(left) == 1: return left, np.ones(1)
    k = [CI[c] for c in left]
    with torch.inference_mode(): x = P.hn.pol(P.look(B, zicht, played, v)[0])[0, k].float().numpy()
    q = np.exp(x - x.max()); q /= q.sum(); cl = c32(np.array(k)); qc = np.array([q[cl == c].sum() for c in cl]); r = B.rel(mover); code = lambda z: np.array([CI[c] for c in H[z]])
    lp = [CI[c] for c in played] + [k[0]]; KN.logp(r, code(mover), lp, B.level, B.strain, code(du) if r != 2 else code(B.dec), lead=(B.calls, 'NESW'.index(B.dealer), B.vul) if p == 0 else None); n = KN.P[p][0][cl]; m = {c: n[cl == c][0] for c in cl}; n = n / max(sum(m.values()), 1e-9)
    a = MIX['uit' if p == 0 else 'leider' if r in (0, 2) else 'tegen']; z = (a * n + (1 - a) * qc) * q / qc; return left, z / z.sum()
def kies(P, B, H, played, mover, rng):
    l, z = kans(P, B, H, played, mover); return l[int(rng.choice(len(l), p=z))]
def partij(P, B, H, rng, tot=52):
    pl = []
    while len(pl) < tot: pl.append(kies(P, B, H, pl, P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[2] if pl else P.R.LHO[B.dec], rng))
    return pl
