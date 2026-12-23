"""Gelijke kaarten midden in een slag, en Bens vaste kaart uit een aaneengesloten rij. python -m tests.test_gelijk"""
import json, glob
import numpy as np
from robot.player import O, CI, CARDS, SEATS, Board
from robot.weger import vaste_kaart
from robot.table import deal
def g(kaarten, eerder, slag): return O.equivalent_groups(kaarten, eerder)
def test_groepen():
    for k, weg, n in ((['SJ', 'S8'], ['ST', 'S9'], 2), (['SA', 'SQ'], ['SK'], 2), (['SJ', 'ST'], ['SK'], 1)): assert len(g(k, [], weg)) == n
    assert len(g(['SJ', 'S9'], ['ST'], [])) == 1
def test_rij():
    def f(hand, r, speelt):
        own = np.full((1, 52), 3 if r != 3 else 1, np.int8)
        for c in hand: own[0, CI[c]] = r
        return float(vaste_kaart(own, [CI['S2'], CI[speelt]], 1, r, np.array([-1.]))[0])
    lo, hi = np.log(.005), np.log(.995)
    assert abs(f(['SQ', 'SJ'], 0, 'SJ') - lo) < 1e-9 and abs(f(['SQ', 'SJ'], 1, 'SJ') - hi) < 1e-9 and abs(f(['SQ', 'SJ'], 0, 'SQ') - hi) < 1e-9
    assert f(['SQ', 'ST'], 1, 'ST') == -1. and f(['SQ', 'SJ'], 2, 'SJ') == 0. and f(['SQ'], 1, 'SQ') == -1.
def test_gok():
    from types import SimpleNamespace as N; from robot.player import Player
    hand = 'SK S8 S7 S5 HQ HJ H9 H4 DA D8 D5 CK C5'.split(); gr = [[c] for c in hand]; T = np.zeros((13, 2, 14)); T[:, :, 9] = 1; dd = np.full((13, 2), 9); t, d = Player.gok(N(bon_sa=.3), T, dd, gr, hand)
    for X in (t, d):
        assert np.allclose(X.sum(-1), 1); e = 9 - (X @ np.arange(14.))[:, 0]; assert [c for c, x in zip(hand, e) if abs(x - .3) < 1e-9] == ['S8', 'S7', 'S5', 'H9', 'H4'] and all(abs(x) < 1e-9 or abs(x - .3) < 1e-9 for x in e)
def telling(map_='bench/uit'):
    """hoe vaak klopt de regel in echte partijen van Ben?"""
    from bench.speel import lees, bieding; G = bieding(map_); ja = nee = 0; R = O._rdd_play()
    for v in ('fs', 'c', 'nu,vk=0'):
        for i, r in lees(map_, v).items():
            if 'RB' not in r: continue
            B = Board(SEATS[i % 4], G[i]['vul'], G[i]['calls']); h = deal(i); own = np.zeros((1, 52), np.int8)
            for x in range(4): own[0, h[x]] = (x - B.di) % 4
            for k in ('RB', 'BR'):
                c = [CI[r[k][1][j:j + 2]] for j in range(0, 104, 2)]; se = R.history_seats([CARDS[x] for x in c], R.LHO[B.dec], B.trump)[0]
                for q in range(52):
                    b = B.rel(se[q])
                    if q % 4 == 0 or c[q] // 13 != c[q // 4 * 4] // 13 or (b in (0, 2)) != (k == 'BR') or b == 2: continue
                    y = vaste_kaart(own, c, q, b, np.array([-1.]))[0]
                    if y != -1.: ja += y > -.1; nee += y < -.1
    return ja, nee
if __name__ == '__main__': test_groepen(); test_rij(); test_gok(); print('regel klopt, klopt niet:', telling()); print('GELIJK OK')
