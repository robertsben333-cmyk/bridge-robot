"""Declarer's view: the chance of making with East/West hidden, and the correction that brings the per-layout numbers
in line with it.

The per-layout models (v8) see all 52 cards. On a layout where declarer has to guess they still rate the contract as
likely to make, and two layouts declarer cannot tell apart can both come out high. The view model (Kaggle notebook
'rdd leiderzicht', model_view_noauction.pt) is the same network trained with East/West hidden: declarer, dummy and,
when given, the opening lead. Its P(make) is what experts really score from that seat, so the per-layout numbers of
the layouts declarer cannot tell apart must average to it.

  view_predict(ns, '4H', 'S', lead='DA')           P(make) and tricks from declarer's seat
  per_lead_corrected(deal, '4H', 'S', n=1000)      per opening lead: v8 on this layout, the view, and v8 shifted so
                                                   that its average over the dealt layouts equals the view
"""
import time
import numpy as np
import pandas as pd

from . import deal as DL
from . import play as PLAY
from .engine import make_rows, CLASSES, V


def _view_rows(ns, level, strain, dbl, dec, vul, scoring, leads):
    """One row per lead (None: lead unknown) in the frame the view model reads. No double dummy is needed."""
    a, b = ns[dec].split('.'), ns[DL.PARTNER[dec]].split('.')
    hid = '.'.join(''.join(r for r in DL.RANKS if r not in a[i] + b[i]) for i in range(4))
    hands = {dec: ns[dec], DL.PARTNER[dec]: ns[DL.PARTNER[dec]], DL.LHO[dec]: hid, DL.RHO[dec]: '...'}
    need = level + 6; rows = []
    for ld in leads:
        r = dict(deal_pbn=DL.to_pbn_lin(hands), level=level, strain=strain, declarer=dec, dbl=dbl, vul=DL.vul_code(vul),
                 scoring=DL.scoring_code(scoring), auction=None, dealer=None, lead=ld, seg=87955, dd=need,
                 leads_beating=0, lead_dd=None)
        for si, s in enumerate(DL.SUITS):
            r[f'hold_{s}'] = DL.holding_key(hands, dec, si)
        rows.append(r)
    df = pd.DataFrame(rows)
    df['nt'] = (df['strain'] == 'N').astype(int)
    df['denom'] = np.where(df['strain'] == 'N', 'NT', np.where(df['strain'].isin(['S', 'H']), 'major', 'minor'))
    df['scoring_label'] = df['scoring'].map({'I': 'IMPs', 'P': 'matchpoints', 'B': 'board-a-match'}).fillna('other')
    df['decl_vul'] = [V.decl_vul(v, d) for v, d in zip(df['vul'], df['declarer'])]
    df['need'] = df['level'] + 6; df['margin'] = 0
    return df


def _engine():
    from .api import engine
    return engine()


def view_predict(known_hands, contract, declarer, lead=None, vul='none', scoring='IMPs', leads=None):
    """P(make) from declarer's seat. known_hands: declarer and dummy. lead: a card ('DA') or None for 'before the lead'.
    leads: a list of leads to get several at once (None entries allowed). Classes are tricks relative to the contract."""
    level, strain, dbl = DL.parse_contract(contract); dec = DL.parse_seat(declarer)
    ns = {DL.parse_seat(k, 'hand'): DL.norm_hand(v) for k, v in known_hands.items() if v}
    if dec not in ns or DL.PARTNER[dec] not in ns:
        raise DL.InputError('the view needs the hands of declarer and dummy')
    ask = [DL.norm_card(x) if x else None for x in (leads if leads is not None else [lead])]
    m = _engine().model('view')
    P = m.run(_view_rows(ns, level, strain, dbl, dec, vul, scoring, ask), raw=True)[0]
    need = level + 6; out = []
    for ld, p in zip(ask, P):
        out.append(dict(lead=ld, p_make=float(p[3:].sum()), expected_tricks=float(need + (p * CLASSES).sum()),
                        classes=[float(x) for x in p]))
    return out if leads is not None else out[0]


def shift_to(p, w, target, lo=-12.0, hi=12.0):
    """The shift d on the logit scale for which sum(w * sigmoid(logit(p) + d)) equals target. Returns (d, shifted p).
    One number moves every layout the same way, so the order of the layouts stays as the model has it."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); w = np.asarray(w, float); w = w / w.sum()
    z = np.log(p / (1 - p)); f = lambda d: float((w / (1 + np.exp(-(z + d)))).sum())
    target = float(np.clip(target, 1e-4, 1 - 1e-4))
    for _ in range(60):
        mid = (lo + hi) / 2
        if f(mid) < target: lo = mid
        else: hi = mid
    d = (lo + hi) / 2
    return d, 1 / (1 + np.exp(-(z + d)))


def per_lead_corrected(deal, contract, declarer, n=1000, vul='none', scoring='IMPs', seed=0, model='no_auction'):
    """All four hands known. Per opening lead of the leader:
      p_layout     the per-layout model after that lead, on this layout (what the app shows now)
      p_view       the view model: declarer and dummy plus this lead
      mean_layout  the per-layout model averaged over n dealt East/West layouts, weighted by how likely the leader
                   chooses this lead from each hand
      p_corrected  p_layout after the shift that makes mean_layout equal p_view
    Leads the leader holds on fewer than 20 effective layouts keep p_corrected None."""
    from .api import _sim_cases, _tdists
    t0 = time.time()
    hands = DL.deal_hands(deal); level, strain, dbl = DL.parse_contract(contract); dec = DL.parse_seat(declarer)
    need = level + 6; ns = {dec: hands[dec], DL.PARTNER[dec]: hands[DL.PARTNER[dec]]}
    m = _engine().model(model)
    if not m.lead_mix:
        raise DL.InputError('the per-layout model has no numbers per lead')
    real = make_rows(_sim_cases([hands], level, strain, dbl, dec, vul, scoring))
    P0, Le0, Q0, held0, ddl0 = m.run(real)
    deals, _ = PLAY.sample({s: DL.hand_cards(h) for s, h in ns.items()}, None, None, n, np.random.default_rng(seed), 2_000_000)
    df = make_rows(_sim_cases(deals, level, strain, dbl, dec, vul, scoring))
    P, Le, Q, held, ddl = m.run(df)
    cards = [j for j in np.where(held0[0])[0] if ddl0[0, j] >= 0]
    names = [DL.SUITS[j // 13] + DL.RANKS[j % 13] for j in cards]
    views = {v['lead']: v['p_make'] for v in view_predict(ns, contract, dec, vul=vul, scoring=scoring, leads=names)}
    out = []
    for j, name in zip(cards, names):
        p_lay = float(_tdists(Q0[0, j][None], np.array([int(ddl0[0, j])]))[0, need:].sum())
        row = dict(card=name, dd_after=int(ddl0[0, j]), p_expert=float(Le0[0, j]), p_layout=p_lay, p_view=views[name],
                   mean_layout=None, p_corrected=None, shift=None, effective_n=0.0)
        has = held[:, j] & (ddl[:, j] >= 0); w = Le[has, j].astype(float)
        if has.sum() and w.sum() > 0:
            ess = float(w.sum() ** 2 / (w ** 2).sum()); row['effective_n'] = round(ess, 1)
            q = _tdists(Q[has, j], ddl[has, j].astype(int))[:, need:].sum(1)
            row['mean_layout'] = float((w * q).sum() / w.sum())
            if ess >= 20:
                d, _ = shift_to(q, w, views[name]); z = np.log(np.clip(p_lay, 1e-6, 1 - 1e-6) / (1 - np.clip(p_lay, 1e-6, 1 - 1e-6)))
                row['shift'] = float(d); row['p_corrected'] = float(1 / (1 + np.exp(-(z + d))))
        out.append(row)
    out.sort(key=lambda r: -r['p_expert'])
    return dict(contract=contract, declarer=dec, need=need, model=m.name, n=len(deals), seconds=round(time.time() - t0, 1), leads=out)
