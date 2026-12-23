"""Keep adding deals until the margin of error is small enough.

The calculation is run with n deals; when its headline margin of error (95%, in shares: 0.02 = 2 percentage points)
is above the target, it runs again with as many deals as that margin asks for (n grows with the square of the
ratio), up to n_max. The seed is fixed for all rounds, so a larger run deals the same first deals again plus new ones
(play.sample and rdd_play take accepted deals in order); their double dummy comes from dds.py's cache, so a round
costs about the new deals only.

Headline margin per question:
  declarer   P(make) single dummy (its standard error over the deals) and the DD-simulatie share
  lead       the down share of the best lead, DD-simulatie and single dummy (binomial)
  bidding    the 'maakt' share of every option, DD-simulatie and single dummy (binomial)
  options    the best card (group) per kaart: single dummy and DD-gemiddelde, from the effective number of layouts
"""
import math
import numpy as np

from . import progress


def _bin(p, n):
    return 1.96 * math.sqrt(max(p * (1 - p), 0.0) / max(n, 1)) if p is not None else 0.0


def margin(kind, r):
    """The headline 95% margin of error of a result (a share), or None when there is nothing to measure."""
    if not isinstance(r, dict) or r.get('error'):
        return None
    if kind == 'declarer':
        n = r.get('n_accepted') or 0
        ms = [_bin(r.get('sd_p_make'), n)]
        if r.get('p_make_se') is not None: ms.append(1.96 * r['p_make_se'])
        return max(ms)
    if kind == 'lead':
        n = r.get('n_accepted') or 0; T = r.get('lead_table') or []; ms = []
        for key, best in (('sd', r.get('sd_best')), ('re', r.get('re_best'))):
            if best is not None and best < len(T) and T[best].get(key):
                ms.append(_bin(T[best][key]['down'], n))
        return max(ms) if ms else None
    if kind == 'bidding':
        n = r.get('n_accepted') or 0; ms = []
        for o in r.get('options') or []:
            for key in ('sd', 're'):
                if o.get(key): ms.append(_bin(o[key]['made'], n))
        return max(ms) if ms else None
    if kind == 'options':
        c = (r.get('cards') or [None])[0]
        return max(c['p_make_moe'], c['dd_make_moe']) if c else None
    return None


def run(kind, fn, kw, target, n_max, n_key='n'):
    """fn(**kw) until margin(kind, result) <= target or kw[n_key] reaches n_max. Adds to the result: moe (reached),
    moe_target, rounds (n and margin per round)."""
    if kw.get('seed') is None:
        kw['seed'] = int(np.random.default_rng().integers(1, 2 ** 31 - 1))
    n = int(kw[n_key]); n_max = max(int(n_max or n), n); rounds = []
    while True:
        progress.report(f'ronde {len(rounds) + 1}: {n} deals', None, None)
        r = fn(**kw); m = margin(kind, r); rounds.append(dict(n=n, moe=m))
        if m is None or m <= target or n >= n_max:
            break
        want = int(math.ceil(n * (m / target) ** 2 * 1.1 / 50.0) * 50)
        n = min(n_max, max(want, n + 50)); kw[n_key] = n
        progress.report(f'foutmarge ±{100 * m:.1f}%: verder met {n} deals', None, None)
    if isinstance(r, dict):
        r.update(moe=m, moe_target=target, rounds=rounds, moe_reached=m is not None and m <= target)
    return r
