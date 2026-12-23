"""rdd_play.evaluate with the same numbers in a fraction of the time.

rdd_play.evaluate (rdd/_vendor, byte-identical to Kaggle) asks DDS for one position at a time: the full deal of
every layout (board_rows), every layout again for each card a hidden player has already played (the weighting), and
every layout once more for the position now. Five tricks into a hand, 200 layouts make 2,400 single DDS calls, about
three quarters of the run time, on one core. This module takes the same steps in the same order, with the same
sampling, features and network calls, but:
  * hands DDS all positions of a step as one batch (dds.solve: chunks of 200, solved on all cores);
  * in the weighting asks DDS for the best card only (solutions 1): the weighting uses only the best value;
  * in the weighting skips the layouts where the hidden player had only that one legal card: the policy gives it
    chance 1 there, so neither DDS nor the network is needed.
The table equals rdd_play.evaluate's (to about 1e-7: the network sees fewer rows per batch in the weighting). RDD_SLOW_EVAL=1 runs the original instead (options.py), for comparison.

sampler: optional f(n, rng) -> layouts ({seat: list of 13 cards}) in place of rdd_play.sample_layouts, for eisen
rdd_play cannot express (options.py deals those with play.sample, vectorised).
"""
import collections, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

from . import dds, progress, vk4

_SUIT_NAME = {'S': 'spades', 'H': 'hearts', 'D': 'diamonds', 'C': 'clubs'}


class _Named:
    __slots__ = ('name',)

    def __init__(self, name):
        self.name = name


class _Card:
    """What rdd_play.ckey reads of an endplay card: suit.name ('spades') and rank.name ('RA')."""
    __slots__ = ('suit', 'rank')

    def __init__(self, code):
        self.suit = _Named(_SUIT_NAME[code[0]]); self.rank = _Named('R' + code[1])


def _position(R, h, dec, strain, trump, hist):
    """The dds.solve input after the cards in hist: what endplay's Deal.play(...) leaves for solve_board."""
    seats, _, to_move = R.history_seats(hist, R.LHO[dec], trump)
    k0 = len(hist) // 4 * 4; trick = list(hist[k0:])
    gone = set(hist)
    return dict(remain={s: [c for c in h[s] if c not in gone] for s in 'NESW'}, strain=strain,
                first=seats[k0] if trick else to_move, trick=trick)


def board_rows(R, lay, sp, strain):
    """rdd_play.board_rows, with the full deals solved as one batch beforehand."""
    dec = sp['declarer']
    res = dds.solve([dict(remain={s: list(h[s]) for s in 'NESW'}, strain=strain, first=R.LHO[dec], trick=[]) for h in lay], label='double dummy: verdelingen')
    it = iter(res); orig = R.solve_board
    R.solve_board = lambda D: [(_Card(c), v) for c, v in next(it).items()]
    try:
        return R.board_rows(lay, sp)
    finally:
        R.solve_board = orig


KEEP_MAX = 4000               # deals whose features stay in memory (about 4 kB each), of the last board only
_KEPT = {'key': None, 'rows': collections.OrderedDict()}


def deal_features(R, lay, sp, strain, lab, keep=None):
    """rdd_play.static_features of the layouts: (S, C, AC, AS, own, number of deals that were still known). They depend
    on the full deal and on the board, not on the cards played, so with keep (a key for the board: hands, contract,
    auction, eisen, level, model) the deals that carry over from the previous card (play.sample, keyed) are not done
    again. Every row is computed on its own, so the numbers are the same."""
    if keep is None:
        return (*R.static_features(board_rows(R, lay, sp, strain), lab), 0)
    if _KEPT['key'] != keep:
        _KEPT['rows'].clear(); _KEPT['key'] = keep
    rows = _KEPT['rows']; ids = []; new = {}
    for h in lay:
        a = bytearray(52)
        for k, s in enumerate('NESW'):
            for c in h[s]: a[R.CI[c]] = k
        a = bytes(a); ids.append(a)
        if a not in rows: new.setdefault(a, h)
    if new:
        F = R.static_features(board_rows(R, list(new.values()), sp, strain), lab)
        for i, a in enumerate(new): rows[a] = tuple(x[i].copy() for x in F)
    out = tuple(np.stack([rows[a][j] for a in ids]) for j in range(5))
    for a in ids: rows.move_to_end(a)
    while len(rows) > KEEP_MAX: rows.popitem(last=False)
    return (*out, len(set(ids)) - len(new))


def evaluate(R, sp, net, lab, n=200, weight=1, seed=0, sampler=None, keep=None):
    """As rdd_play.evaluate(sp, net, lab, n, weight, seed); R is the rdd_play module; keep: see deal_features."""
    rng = np.random.default_rng(seed); t0 = time.time()
    dec = sp['declarer']; side = {dec, R.PARTNER[dec]}; need = int(sp['contract'][0]) + 6
    trump = sp['contract'][1] if sp['contract'][1] in R.SUITS else None
    strain = sp['contract'][1].replace('T', 'N')
    rel = {dec: 0, R.LHO[dec]: 1, R.PARTNER[dec]: 2, R.LHO[R.PARTNER[dec]]: 3}
    hist = sp.get('played', []); p = len(hist)
    seats, winners, mover = R.history_seats(hist, R.LHO[dec], trump)
    won = sum(w in side for w in winners); k = len(winners)
    lay = sampler(n, rng) if sampler is not None else R.sample_layouts(sp, n, rng)
    if not lay: raise ValueError('no layout satisfies the constraints')
    t_sample = time.time()
    progress.report('verdelingen', len(lay), n)
    progress.report('kenmerken', None, None); S, C, AC, AS, own, reused = deal_features(R, lay, sp, strain, lab, keep)
    gAC, gAS = torch.from_numpy(AC.astype(np.int64)), torch.from_numpy(AS.astype(np.int64))
    t_feat = time.time()

    logw = np.zeros(len(lay)); N = len(lay)
    if weight:                      # chance that the hidden players chose the cards they did
        hidden = [s for s in 'NESW' if not sp['hands'].get(s)]
        steps = []                  # per hidden card: its position, the legal cards per layout, the layouts with a choice
        for q in range(p):
            if seats[q] not in hidden: continue
            sub = hist[:q]; s_, w_, mv = R.history_seats(sub, R.LHO[dec], trump); wn = sum(w in side for w in w_)
            played_set = {R.CI[c] for c in sub}
            legal = np.zeros((N, 52), bool)
            for i in range(N):
                mine = [R.CI[c] for c in lay[i][mv] if R.CI[c] not in played_set]
                if q % 4:
                    led = hist[q // 4 * 4][0]; fol = [m for m in mine if R.CARDS[m][0] == led]; mine = fol or mine
                legal[i, mine] = True
            # a layout where this was the only legal card: its chance is 1, as the softmax over one card gives
            rows = np.where(legal.sum(1) > 1)[0]
            if len(rows): steps.append((q, sub, w_, mv, wn, legal, rows))
        pos = [_position(R, lay[i], dec, strain, trump, sub) for q, sub, w_, mv, wn, legal, rows in steps for i in rows]
        # Vkaart 4 reads the double dummy cost of every legal card, so there DDS gives all cards instead of the best one
        four = getattr(net, 'vk4', False) and not os.environ.get('RDD_VK4_LICHT')
        sol = dds.solve(pos, solutions=3 if four else 1, label='double dummy: weging') if pos else []
        best = [max(r.values()) for r in sol]
        o = 0
        for j, (q, sub, w_, mv, wn, legal, rows) in enumerate(steps):
            progress.report('model: weging', j, len(steps))
            rem = 13 - len(w_); b = best[o:o + len(rows)]; co = vk4.cost_rows(sol[o:o + len(rows)], R.CI) if four else None; o += len(rows)
            dd_ = [wn + (x if mv in side else rem - x) for x in b]
            xs, xc = R.state_inputs(S[rows], C[rows], own[rows], sub, np.array(dd_, float), need, wn, rel[mv])
            with torch.no_grad(): _, pol = net(xs, xc, gAC[rows], gAS[rows]) if net.auction else vk4.call(net, xs, xc, co)
            pr = Fn.softmax(pol.masked_fill(~torch.from_numpy(legal[rows]), -1e9), -1).numpy()[:, R.CI[hist[q]]]
            logw[rows] += np.log(np.clip(pr, 1e-6, 1))
    w = np.exp(logw - logw.max()); w /= w.sum(); ess = 1 / np.sum(w ** 2)
    t_weight = time.time()

    per = {}; rem = 13 - k
    for i, tm in enumerate(dds.solve([_position(R, h, dec, strain, trump, hist) for h in lay], label='double dummy: kaarten nu')):
        for c, t in tm.items(): per.setdefault(c, {})[i] = won + (t if mover in side else rem - t)
    rows = []; cost = {}
    # Vkaart 4: what every card of the next player costs, after each option. Not in the first trick: it adds little there
    # (Brier 0.0774 against 0.0777 right after the lead) and doubles the time, with nearly all cards still to be played
    if getattr(net, 'vk4', False) and 4 <= p < 51:
        ask = [(c, i) for c in per for i in sorted(per[c])]
        got = dds.solve([_position(R, lay[i], dec, strain, trump, hist + [c]) for c, i in ask], label='double dummy: kaarten hierna')
        for (c, i), r in zip(ask, got): cost.setdefault(c, []).append(r)
    progress.report('model: kaarten', None, None)
    for c, ddi in per.items():
        idx = np.array(sorted(ddi)); dd1 = np.array([ddi[i] for i in idx], float)
        h2 = hist + [c]; s2, w2, mv2 = R.history_seats(h2, R.LHO[dec], trump); wn2 = sum(x in side for x in w2)
        xs, xc = R.state_inputs(S[idx], C[idx], own[idx], h2, dd1, need, wn2, rel[mv2])
        with torch.no_grad(): res, _ = net(xs, xc, gAC[idx], gAS[idx]) if net.auction else vk4.call(net, xs, xc, vk4.cost_rows(cost[c], R.CI) if c in cost else None)
        P = Fn.softmax(res, -1).numpy(); cls = dd1[:, None] + np.arange(-3, 4)[None]
        pm = (P * (cls >= need)).sum(1); et = dd1 + P @ np.arange(-3, 4); ww = w[idx] / w[idx].sum()
        rows.append(dict(card=c, p_make=float(ww @ pm), e_tricks=float(ww @ et), dd_make=float(ww @ (dd1 >= need)), layouts=len(idx)))
    Rt = pd.DataFrame(rows).sort_values('p_make', ascending=False)
    t1 = time.time()
    return Rt, dict(mover=mover, layouts=len(lay), ess=float(ess), seconds=t1 - t0, reused=reused,
                    timing=dict(sampling=t_sample - t0, deals_features=t_feat - t_sample, weighting=t_weight - t_feat,
                                options=t1 - t_weight))
