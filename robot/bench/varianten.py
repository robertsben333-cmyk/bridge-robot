"""Varianten voor bench.speel: naam -> tafel."""
import numpy as np, torch, torch.nn.functional as Fn
from robot.player import *
from robot import table as TA
class Ziener(Player):
    """Ziet alle handen (vals spel): alleen om het plafond te meten. Double dummy beste kaart, bij gelijk wat mensen spelen."""
    def __init__(s, **k): super().__init__(n=2, **k); s.alles = None
    def kies(s, B, hands, played, viewer):
        H = {SEATS[i]: [CARDS[c] for c in s.alles[i]] for i in range(4)}; r = dds.solve([FP._position(s.R, H, B.dec, B.strain, B.trump, played)])[0]
        g = [c for c in r if r[c] == max(r.values())]; h = s.look(B, hands, played, viewer)[0]
        with torch.inference_mode(): lp = Fn.log_softmax(s.hn.pol(h)[0, [CI[c] for c in g]].float(), 0).numpy()
        return g[int(np.argmax(lp))], {}
    def card(s, B, hands, played, viewer=None):
        R = s.R; mv = R.history_seats(played, R.LHO[B.dec], B.trump)[2]; du = R.PARTNER[B.dec]; v = B.dec if mv == du else mv; return s.kies(B, {x: hands[x] for x in {v, du}}, played, v)
    def lead(s, B, hand, viewer=None): l = s.R.LHO[B.dec]; return s.kies(B, {l: hand}, [], l)
class ZienerTafel(TA.Table):
    def play(s, hands, *a, **k): s.robot.alles = hands; return super().play(hands, *a, **k)
SIG = dict(wij='xavier', zij='geen')
def speler(v):
    """naam, met opties achter een komma: 'v0', 'sig', 'v0,n=96,dd=0'"""
    n, *o = v.split(','); k = {a: float(b) if '.' in b else int(b) for a, b in (x.split('=') for x in o)}
    from robot.player import OUD, TEGEN_BEN, SNEL
    if 'wij' in k: k['sig'] = dict(wij=('mens', 'xavier')[k.pop('wij')], zij='mens')      # wij=0: zonder onze afspraken, spelen en lezen
    return Player(**{**(OUD if n not in ('nu', 'n2', 'n3', 'n4', 'n4s', 'n5') else TEGEN_BEN), **{'nu': {}, 'n2': SNEL, 'n3': dict(SNEL, nlead=200, tol=.3, tol_sl=.15, afg=.08), 'n4': dict(SNEL, nlead=200, tol=.3, tol_sl=.15, afg=.08, bm=1, kbm=.75), 'n4s': dict(SNEL, nlead=200, tol=.3, tol_sl=.15, afg=.08, bm=1, kbm=.75, nv=80, kap=12, trek=192), 'n5': dict(SNEL, nlead=200, tol=.3, tol_sl=.15, afg=.08, bm=1, kbm=.75, snelt=1), 'v0': {}, 'b': dict(bayes=1), 'c': dict(bayes=1, slag=.5, vloer=.002, trek=384), 'd': dict(bayes=1, slag=.5, vloer=.002, trek=384, nv=160), 'e': dict(bayes=1, slag=.5, vloer=.002, trek=384, nv=160), 'f': dict(bayes=1, slag=.5, vloer=.002, trek=384, nv=160, kben=1, kt=1.), 'fs': dict(bayes=1, slag=.5, vloer=.002, trek=384, nv=160, kben=1, kt=1., sig=dict(wij='xavier', zij='mens')), 'f2': dict(bayes=1, slag=.5, vloer=.002, trek=384, nv=160, kben=2, kt=1.), 'dsig': dict(bayes=1, slag=.5, vloer=.002, trek=384, nv=160, sig=dict(wij='xavier', zij='mens')), 'dk': dict(bayes=1, slag=.5, vloer=.002, trek=384, nv=160, kijk=1), 'bsig': dict(bayes=1, sig=dict(wij='xavier', zij='mens')), 'sig': dict(sig=SIG), 'geen': dict(sig=dict(wij='geen', zij='geen')), 'lees': dict(sig=dict(wij='mens', zij='geen'))}[n], **k})
def tafel(v, ben, sp=None): return ZienerTafel(ben, Ziener()) if v == 'ziener' else TA.Table(ben, sp or speler(v))
def warm(P):
    """een uitkomst en twee kaarten laten rekenen, zodat alle tabellen geladen zijn voordat de processen splitsen"""
    B = Board('N', 'none', '1N P 3N P P P', 'IMPs', 'ben'); h = [sorted(np.random.default_rng(0).permutation(52)[i * 13:i * 13 + 13]) for i in range(4)]; H = {SEATS[i]: [CARDS[c] for c in x] for i, x in enumerate(h)}
    def proef(): P.pool = {}; c, _ = P.lead(B, H['E']); P.card(B, {'N': H['N'], 'S': H['S']}, [c]); P.pool = {}
    proef()
    if getattr(P, 'heel', 0): from robot import heel; heel.zet(P, proef)
