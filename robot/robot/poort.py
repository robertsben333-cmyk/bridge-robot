"""Poort: een klein gradient-model dat per beslissing zegt of Vkaart het rekenen waard is (idee van Xavier, 23 december 2026).

Het ziet alleen wat double dummy en de speelgewoonte al opleverden, dus niets extra's en niets van andermans hand. Het voorspelt hoeveel
IMP's de keuze volgens Vkaart erop vooruitgaat; onder de drempel beslist double dummy alleen. Leren: bench/poort.py."""
import os, pickle
import numpy as np
NAMEN = ['kaart', 'plek', 'nt', 'leider', 'groepen', 'verdelingen', 'los', 'gat', 'dichtbij02', 'dichtbij05', 'dichtbij15', 'kleuren05', 'mens_keus', 'mens_ander', 'mens_som05', 'spreiding', 'marge', 'maakkans', 'niveau', 'bereik', 'sd_marge', 'gelijk_dd', 'ess']
def kenmerken(B, p, sign, gr, DD, w, UD, hum, ess):
    """DD (kaarten, verdelingen) slagen voor de leider; UD oordeel van double dummy (leiderskant); hum kans per groep volgens HandNet"""
    v = sign * UD; o = np.argsort(-v); k = o[0]; d = sign * DD; n5 = [i for i in o if v[k] - v[i] <= .05]; m = DD[k] - B.need; mu = float(m @ w)
    return np.array([p, p % 4, B.strain == 'N', sign > 0, len(gr), DD.shape[1], (d.max(0) - d[k]) @ w, v[k] - v[o[1]], *(np.sum(v[k] - v <= x) for x in (.02, .05, .15)), len({gr[i][0][0] for i in n5}), hum[k], max(hum[i] for i in o[1:]), sum(hum[i] for i in n5), np.std(v), mu, w @ (m >= 0), B.level, v[k] - v.min(), float(((m - mu) ** 2 @ w) ** .5), np.mean((d == d[k]).all(1)), ess], np.float32)
class Poort:
    def __init__(s, pad=None):
        with open(pad or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'poort.pkl'), 'rb') as f: s.m = pickle.load(f)      # eigen bestand, gemaakt door bench/poort.py
        assert s.m['namen'] == NAMEN
    def winst(s, x):
        """verwachte winst in IMP's van Vkaart erbij; bomen als tabellen, zonder scikit-learn"""
        t = s.m['basis']
        for f, dr, l, r, w in s.m['bomen']:
            i = 0
            while l[i] >= 0: i = l[i] if x[f[i]] <= dr[i] else r[i]
            t += w[i]
        return float(np.exp(t) if s.m.get('exp') else t)
