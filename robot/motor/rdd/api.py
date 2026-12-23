"""The three questions: predict, per_lead, simulate."""
import json
import os
import threading
import time
import traceback
import numpy as np

from . import deal as DL
from .engine import Engine, make_rows, CLASSES

_ENGINE = None


def engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine()
    return _ENGINE


def _trick_dist(P, dd):
    """Residual classes -3..+3 around DD -> probabilities per trick count 0..13 (outside 0..13 clipped, as in
    phase3.imp_errors)."""
    T = np.zeros(14)
    for c, p in zip(CLASSES, P):
        T[int(np.clip(dd + c, 0, 13))] += p
    return T


def _summary(P, dd, need):
    T = _trick_dist(P, dd)
    return dict(p_make=float(T[need:].sum()), expected_tricks=float((T * np.arange(14)).sum()),
                dist={int(t): float(T[t]) for t in range(14) if T[t] > 5e-4}, classes=[float(x) for x in P])


def _tdists(Pc, dd):
    """Vectorised _trick_dist: Pc (..., 7) residual classes, dd (...) DD tricks -> (..., 14)."""
    idx = np.clip(np.asarray(dd)[..., None] + CLASSES, 0, 13).astype(int)
    T = np.zeros(idx.shape[:-1] + (14,))
    for k in range(len(CLASSES)):
        T += (np.arange(14) == idx[..., k, None]) * Pc[..., k, None]
    return T


def _onehot(t):
    t = np.asarray(t, dtype=int); return (np.arange(14) == np.clip(t, 0, 13)[..., None]).astype(float)


def _score_vec(level, strain, dbl, vul_flag):
    """Duplicate score for declarer by number of tricks 0..13."""
    from .engine import V3
    return np.array([V3.dup_score(level, strain, dbl, bool(vul_flag), t) for t in range(14)], dtype=float)


def _compare_leads(T, need, score):
    """T (L, n, 14): declarer's trick distribution per lead and deal. Per lead, from the defenders' side:
    down (share of deals set), tricks (mean declarer tricks), imp (mean IMPs against the best lead, with its standard
    error), mp (matchpoint share against the other leads) and dist. The best lead is the one with the highest mean
    IMP result against all leads. Outcomes under two leads are treated as independent within a deal, which is exact
    for double dummy and an approximation for the realistic distributions."""
    from .engine import V3
    L, n, _ = T.shape
    diff = score[None, :] - score[:, None]                     # [i, j] = score(j) - score(i): defence gains when i < j
    G = np.sign(diff) * V3.imps(diff)
    W = (np.arange(14)[:, None] < np.arange(14)[None, :]) + 0.5 * np.eye(14)
    M = np.einsum('and,bnd->abn', T @ G, T)                    # IMPs of lead a against lead b, per deal
    MP = np.einsum('and,bnd->abn', T @ W, T)
    best = int(np.argmax(M.mean(axis=(1, 2)))) if L > 1 else 0
    out = []
    for a in range(L):
        v = M[a, best]
        out.append(dict(down=float(T[a, :, :need].sum(-1).mean()), tricks=float((T[a] * np.arange(14)).sum(-1).mean()),
                        imp=float(v.mean()), imp_se=float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
                        mp=float(np.delete(MP[a], a, axis=0).mean()) if L > 1 else None,
                        dist={int(t): float(x) for t, x in enumerate(T[a].mean(0)) if x > 5e-4}))
    return out, best


def _group_leads(cards, dd_by_card):
    """Equivalent leads, as Bridge Compass shows them: touching cards of one suit (KQ, 98) that give declarer the same
    number of tricks on every deal. cards in the leader's hand; dd_by_card {card: array over deals}."""
    groups = []
    for su in DL.SUITS:
        cs = sorted([c for c in cards if c[0] == su], key=lambda c: DL.RANKS.index(c[1]))
        for c in cs:
            g = groups[-1] if groups else None
            if (g and g[-1][0] == su and DL.RANKS.index(c[1]) == DL.RANKS.index(g[-1][1]) + 1
                    and np.array_equal(dd_by_card[c], dd_by_card[g[-1]])):
                g.append(c)
            else:
                groups.append([c])
    return groups


def _case(deal, contract, declarer, vul, scoring, auction, dealer, constraints=None):
    hands = DL.deal_hands(deal)
    level, strain, dbl = DL.parse_contract(contract)
    dec = DL.parse_seat(declarer)
    auc = DL.norm_auction(auction)
    if auc is not None:
        if dealer is None:
            raise DL.InputError('with an auction the dealer is needed')
        dealer = DL.parse_seat(dealer, 'dealer')
        ac = DL.auction_contract(auc, dealer)
        if ac is not None and (ac[0], ac[1], ac[3]) != (level, strain, dec):
            raise DL.InputError(f'the auction ends in {ac[0]}{ac[1]} by {ac[3]}, not {level}{strain} by {dec}')
    cons = None
    if constraints:          # v10: {seat: spec} or {'seats': {...}} in the format of constraints.py; read as bounds on points and lengths
        from .constraints import model_cons
        cons = _with_auction(model_cons(constraints)[0], auc, dealer)   # plus what the auction showed, per hand (21 Dec 2026)
    elif auc:                # an auction only: v10 reads what the calls showed (bidcons.py), not the calls themselves
        cons = _auction_cons(auc, dealer)
    return dict(hands=hands, level=level, strain=strain, dbl=dbl, declarer=dec, vul=DL.vul_code(vul),
                scoring=DL.scoring_code(scoring), auction=auc, dealer=dealer if auc else None, constraints=cons)


CURRENT = {'model_v10_3.pt'}      # the current model before the lead (v10.3 since 17 Dec 2026); any other model gets a warning


def _with_auction(cons, auc, dealer):
    """The user's constraints (model boxes per seat) combined with what the auction showed (both must hold), as Vkaart
    does; before 21 Dec 2026 v10.3 dropped the auction as soon as there were constraints. Unchanged without an auction."""
    ac = _auction_cons(auc, dealer) if auc else None
    if not ac: return cons
    if not cons: return ac
    from .constraints import model_cons
    return model_cons({'seats': cons}, {'seats': ac})[0] or cons


_NOTE = threading.local()          # what went wrong in this request without stopping it (server.py shows it with the result)


def take_note():
    """The note of this request, once; or None."""
    n = getattr(_NOTE, 'text', None); _NOTE.text = None
    return n


def _auction_cons(auc, dealer):
    """v10 reads constraints, never calls: what each call showed in vugraph (bidcons.py), as v10 boxes; or None. When
    the translation fails the calculation goes on without the auction, and the result says so (take_note)."""
    if not auc or not dealer or not engine().available().get('cons'):
        return None                      # without model_v10.pt the auction model reads the calls (with a warning)
    try:
        from .bidcons import from_auction
        from .constraints import model_cons
        return model_cons(from_auction(' '.join(auc) if isinstance(auc, (list, tuple)) else auc, dealer))[0]
    except Exception as e:
        traceback.print_exc()
        _NOTE.text = f'Let op: de bieding kon niet worden vertaald ({type(e).__name__}); deze berekening telt haar niet mee.'
        return None


def model_warning(name):
    """A warning when a result comes from an older model than v10.3 (name: a model key, or keys joined by ' + ')."""
    old = []
    for k in str(name or '').split(' + '):
        c = engine().cfg.get(k.strip())
        if c and os.path.basename(c.get('weights', '')) not in CURRENT:
            stem = os.path.basename(c['weights'])[len('model_'):-len('.pt')]; old.append(engine().NAMES.get(stem, stem))
    return f"Let op: deze berekening gebruikt een ouder model ({', '.join(old)}), niet v10.3." if old else None


def _pick(auction, model, constraints=None):
    """The model to use: always the current one (v10.3), also for an auction that shows nothing or could not be translated.
    The old auction model reads the calls themselves; it only steps in when the current model is not there."""
    if model: return model
    if constraints: return 'cons'
    return 'auction' if auction and not engine().available().get('cons') else 'no_auction'


def predict(deal, contract, declarer, vul='none', scoring='IMPs', auction=None, dealer=None, model=None, constraints=None):
    out = _predict(deal, contract, declarer, vul, scoring, auction, dealer, model, constraints); out.pop('_raw'); return out


def _predict(deal, contract, declarer, vul='none', scoring='IMPs', auction=None, dealer=None, model=None, constraints=None, after=None):
    """Realistic trick distribution for one table result.

    deal      PBN ('N:AK52.QJ3.T98.A4 ...') or {'N': 'AK52.QJ3.T98.A4', 'E': ..., 'S': ..., 'W': ...}
    contract  '4S', '3NT', '4HX'; declarer N/E/S/W; vul none/NS/EW/both; scoring IMPs/MP/BAM
    auction   optional, e.g. '1S P 2S P 4S P P P' (closing passes added if missing); needs dealer
    constraints optional, per hand HCP and suit lengths ({seat: spec}, as constraints.py): uses v10 ('cons'),
              which reads the constraints and never the calls
    With an auction only, v10 reads what the calls showed (bidcons.py)."""
    t0 = time.time()
    c = _case(deal, contract, declarer, vul, scoring, auction, dealer, constraints)
    df = make_rows([c]); t1 = time.time()
    m = engine().model(_pick(c['auction'], model, c['constraints']))
    P, Le, Q, held, ddl = m.run(df, after=after)
    dd, need = int(df['dd'][0]), int(df['need'][0])
    out = dict(model=m.name, contract=f"{c['level']}{c['strain'].replace('N', 'NT')}{'X' * c['dbl']}", declarer=c['declarer'],
               dd=dd, need=need, dd_makes=dd >= need, leads_beating=int(df['leads_beating'][0]),
               seconds_dd=round(t1 - t0, 3), seconds=round(time.time() - t0, 3), **_summary(P[0], dd, need))
    S = _score_vec(c['level'], c['strain'], c['dbl'], df['decl_vul'][0] == 'vul')
    out['expected_score'] = float((_trick_dist(P[0], dd) * S).sum()); out['dd_score'] = float(S[dd])
    if getattr(m, 'cons', 0):
        from .constraints import model_cons
        out['constraints'] = c['constraints']; out['constraints_ignored'] = model_cons(constraints)[1] if constraints else []
        out['constraints_from_auction'] = bool(not constraints and c['auction'] and c['constraints'])
    out['model_before_lead'] = _before_name(m)
    out['_raw'] = (P, Le, Q, held, ddl, df, m)
    return out


def _after_name(m):
    """Which model gave the chances after the lead: the average with Vkaart (middel.py), or the model itself."""
    from .middel import NAME
    return NAME if getattr(m, 'mixed', False) else m.name


def _before_name(m):
    """The same for the chance before the lead: since 22 Dec 2026 the average with Vkaart 4."""
    from .middel import NAME
    return NAME if getattr(m, 'mixed0', False) else m.name


def per_lead(deal, contract, declarer, vul='none', scoring='IMPs', auction=None, dealer=None, model=None, constraints=None):
    """Per card the opening leader holds: DD after that lead, the chance an expert leads it (lead head) and, for
    models trained with the lead table (lead_mix, the v8 auction model), the realistic trick distribution after that
    lead (h_cond) and P(make). h_cond has not been validated separately (see README)."""
    r = _predict(deal, contract, declarer, vul, scoring, auction, dealer, model, constraints, after='all')
    P, Le, Q, held, ddl, df, m = r.pop('_raw'); r['model_after_lead'] = _after_name(m)
    need = r['need']; rows = []
    for j in np.where(held[0])[0]:
        card = DL.SUITS[j // 13] + DL.RANKS[j % 13]; d_after = int(ddl[0, j])
        row = dict(card=card, dd_after=d_after, dd_makes=d_after >= need, p_expert=float(Le[0, j]))
        if m.lead_mix and d_after >= 0:
            s = _summary(Q[0, j], d_after, need)
            row.update(p_make=s['p_make'], expected_tricks=s['expected_tricks'], dist=s['dist'])
        rows.append(row)
    cards = [x['card'] for x in rows]; dd_by = {x['card']: np.array([x['dd_after']]) for x in rows}
    c = df.iloc[0]; level, strain, dbl = int(c['level']), c['strain'], int(c['dbl'])
    table, sd_best, re_best = _lead_rows(_group_leads(cards, dd_by), need, _score_vec(level, strain, dbl, c['decl_vul'] == 'vul'),
                                         dd_by, Le, Q if m.lead_mix else None, ddl)
    r.update(lead_table=table, sd_best=sd_best, re_best=re_best, realistic_per_lead=bool(m.lead_mix), scoring=scoring)
    rows.sort(key=lambda x: (-x['p_expert'], x['card']))
    r['leads'] = rows
    r['h_cond'] = bool(m.lead_mix)
    if m.lead_mix:      # lead-weighted mixture, as phase3.mixture (reported next to the direct head)
        w = np.array([x['p_expert'] for x in rows]); pm = np.array([x.get('p_make', np.nan) for x in rows])
        ok = ~np.isnan(pm)
        r['p_make_lead_mix'] = float((w[ok] * pm[ok]).sum() / w[ok].sum()) if ok.any() else None
    return r


# ------------------------------------------------------------------ simulation (modes b and c, and the old one-side view)
from . import play as PLAY


def _sim_cases(deals, level, strain, dbl, dec, vul, scoring, cons=None):
    return [dict(hands=h, level=level, strain=strain, dbl=dbl, declarer=dec, vul=DL.vul_code(vul),
                 scoring=DL.scoring_code(scoring), auction=None, dealer=None, constraints=cons) for h in deals]


def _model_cons(model_constraints, constraints):
    """What the model reads (v10): bounds on points and lengths per hand. model_constraints (every hand, the known
    ones too: what the bidding showed) if given, else the constraints the deals were dealt with."""
    from .constraints import model_cons
    return model_cons(model_constraints if model_constraints is not None else constraints)


def _cons_out(m, mc, ign):
    return dict(model_constraints=mc, model_not_read=ign) if (m is not None and getattr(m, 'cons', 0) and mc) else {}


def _examples(deals, known, dd, pm=None):
    """The dealt hands per deal, for looking at example layouts: the hands that were not given, declarer's double
    dummy tricks on that deal and, with a model, its P(make) for that deal."""
    return [dict(hands={s: d[s] for s in DL.SEATS if s not in known}, dd=int(dd[i]),
                 p=None if pm is None else round(float(pm[i]), 3)) for i, d in enumerate(deals)]


def _known(hands):
    out = {DL.parse_seat(k, 'known hand'): DL.norm_hand(v) for k, v in (hands or {}).items() if v}
    for s, h in out.items():
        if len(DL.hand_cards(h)) != 13:
            raise DL.InputError(f'the hand of {s} has {len(DL.hand_cards(h))} cards, not 13')
    return out


def simulate(known_hands, contract, declarer, constraints=None, n=300, vul='none', scoring='IMPs', seed=None,
             max_tries=500_000, model=None):
    """P(make) and trick distribution with the hands in known_hands fixed and the rest dealt at random within the
    constraints; the no-auction model averaged over the accepted deals."""
    return declarer_play(known_hands, contract, declarer, constraints, None, n, vul, scoring, seed, max_tries, model)


def declarer_play(known_hands, contract, declarer, constraints=None, lead=None, n=300, vul='none', scoring='IMPs',
                  seed=None, max_tries=500_000, model=None, model_constraints=None):
    """Mode b, declarer's view: declarer and dummy known (known_hands), the defenders dealt within the constraints,
    optionally with the opening lead known (then P(make) is the chance after that lead).
      single dummy  share of the deals on which the contract makes double dummy (after the given lead, if any)
      realistic     the model's P(make), averaged over the deals; with a lead the deals are weighted by
                    how likely the model's lead head finds that lead from the leader's hand (what the lead tells you)
    The model reads model_constraints (every hand, what the bidding showed), else the constraints: v10 as bounds on
    points and lengths."""
    t0 = time.time()
    known = _known(known_hands); level, strain, dbl = DL.parse_contract(contract); dec = DL.parse_seat(declarer)
    leader = DL.LHO[dec]; fixed = {s: DL.hand_cards(h) for s, h in known.items()}
    if lead:
        lead = DL.norm_card(lead)
        if any(lead in v for v in fixed.values()):
            raise DL.InputError(f'{lead} is in a known hand, so it cannot be the lead')
        fixed[leader] = fixed.get(leader, []) + [lead]
    deals, tries = PLAY.sample(fixed, constraints, None, n, np.random.default_rng(seed), max_tries); t1 = time.time()
    base = dict(contract=f"{level}{strain.replace('N', 'NT')}{'X' * dbl}", declarer=dec, leader=leader, need=level + 6,
                lead=lead, n_requested=n, n_accepted=len(deals), n_tried=int(tries))
    if not deals:
        return dict(base, seconds=round(time.time() - t0, 2), error='no deal satisfies the constraints')
    mc, ign = _model_cons(model_constraints, constraints)
    model = model or ('cons' if mc else 'no_auction')
    df = make_rows(_sim_cases(deals, level, strain, dbl, dec, vul, scoring, mc)); t2 = time.time()
    need = level + 6; dd = df['dd'].values.astype(int)
    try:
        m = engine().model(model)
    except FileNotFoundError as e:          # no weights yet: single dummy only
        if lead:
            ld = [dict(x.split(':') for x in v.split()) for v in df['lead_dd']]; dd_used = np.array([int(x[lead]) for x in ld])
        else:
            dd_used = dd
        return dict(base, model=None, model_missing=str(e), sd_p_make=float((dd_used >= need).mean()), sd_tricks=float(dd_used.mean()),
                    sd_dist={int(t): float((dd_used == t).mean()) for t in np.unique(dd_used)}, p_make=None,
                    deals=_examples(deals, known, dd_used),
                    seconds=round(time.time() - t0, 2), seconds_sampling=round(t1 - t0, 2), seconds_dd=round(t2 - t1, 2), seconds_model=0)
    j = DL.SUITS.index(lead[0]) * 13 + DL.RANKS.index(lead[1]) if lead else None
    P, Le, Q, held, ddl = m.run(df, after=j); t3 = time.time()
    if lead:
        dd_used = ddl[:, j].astype(int); w = Le[:, j].astype(float); w = w / w.sum()
    else:
        dd_used = dd; w = np.full(len(df), 1 / len(df))
    # with a lead: the chance after that lead (h_cond, averaged with Vkaart), not the one from before it
    if lead and m.lead_mix and (dd_used >= 0).all():
        T = _tdists(Q[:, j], dd_used)
    else:
        T = np.stack([_trick_dist(P[i], dd[i]) for i in range(len(df))])
    pm = T[:, need:].sum(1); Tm = (T * w[:, None]).sum(0)
    ess = float(1 / (w ** 2).sum())
    S = _score_vec(level, strain, dbl, df['decl_vul'].iloc[0] == 'vul')
    # without a given lead: which leads to expect over the dealt hands (the model's lead head), and per lead the
    # chances after that lead (h_cond) with the deals weighted by how likely that lead is from the leader's hand.
    # Only the model itself here: averaging 13 leads per deal with Vkaart would double the time for a small gain.
    leads = None
    if not lead:
        leads = []
        for j in range(52):
            wj = Le[:, j].astype(float); W = float(wj.sum())
            if W <= 1e-9:
                continue
            dj = np.where(wj > 0, ddl[:, j], 0).astype(float); pj = pm
            if m.lead_mix:
                ok = (wj > 0) & (ddl[:, j] >= 0); pj = pm.copy(); pj[ok] = _tdists(Q[ok, j], ddl[ok, j].astype(int))[:, need:].sum(1)
            leads.append(dict(card=DL.SUITS[j // 13] + DL.RANKS[j % 13], p=W / len(df),
                              p_make=float((wj * pj).sum() / W), sd_p_make=float((wj * (dj >= need)).sum() / W),
                              sd_tricks=float((wj * dj).sum() / W), ess=round(W ** 2 / float((wj ** 2).sum()), 1)))
        leads.sort(key=lambda x: -x['p'])
    return dict(base, model=m.name, model_after_lead=_after_name(m) if lead else None, model_before_lead=None if lead else _before_name(m), leads=leads, **_cons_out(m, mc, ign),
                sd_p_make=float((dd_used >= need).mean()), sd_tricks=float(dd_used.mean()),
                sd_dist={int(t): float((dd_used == t).mean()) for t in np.unique(dd_used)},
                p_make=float((w * pm).sum()), p_make_se=float(np.sqrt((w * (pm - (w * pm).sum()) ** 2).sum() / max(ess - 1, 1))),
                expected_tricks=float((Tm * np.arange(14)).sum()), dist={int(t): float(Tm[t]) for t in range(14) if Tm[t] > 5e-4},
                expected_score=float((Tm * S).sum()), sd_score=float(S[np.clip(dd_used, 0, 13)].mean()),
                effective_n=round(ess, 1), seconds=round(time.time() - t0, 2), seconds_sampling=round(t1 - t0, 2),
                seconds_dd=round(t2 - t1, 2), seconds_model=round(t3 - t2, 2),
                deals=_examples(deals, known, dd_used, pm),
                # old field names, kept for the Python API
                p_make_dd=float((dd_used >= need).mean()), dd_dist={int(t): float((dd_used == t).mean()) for t in np.unique(dd_used)})


def _lead_rows(groups, need, score, dd_by, Le=None, Q=None, ddl=None):
    """Grouped lead table: per group the double/single dummy comparison and, when the model has h_cond (Q), the
    realistic one. dd_by {card: DD tricks per deal}; Le, Q, ddl as Model.run returns them."""
    T_sd = np.stack([_onehot(dd_by[g[0]]) for g in groups])
    sd, sd_best = _compare_leads(T_sd, need, score)
    re, re_best = (None, None)
    if Q is not None:
        T_re = []
        for g in groups:
            js = [DL.SUITS.index(c[0]) * 13 + DL.RANKS.index(c[1]) for c in g]
            T_re.append(np.mean([_tdists(Q[:, j], ddl[:, j]) for j in js], axis=0))
        re, re_best = _compare_leads(np.stack(T_re), need, score)
    rows = []
    for k, g in enumerate(groups):
        js = [DL.SUITS.index(c[0]) * 13 + DL.RANKS.index(c[1]) for c in g]
        rows.append(dict(cards=g, sd=sd[k], re=re[k] if re else None,
                         p_expert=float(sum(Le[:, j].mean() for j in js)) if Le is not None else None))
    return rows, sd_best, re_best


def lead_analysis(leader_hand, contract, declarer, constraints=None, n=300, vul='none', scoring='IMPs', seed=None,
                  max_tries=500_000, model=None, auction=None, dealer=None, model_constraints=None):
    """Mode c, the opening leader's view: only the leader's 13 cards known, the other three hands dealt within the
    constraints. Per lead (touching equivalent cards grouped): share of deals it beats the contract, mean tricks for
    declarer, IMPs against the best lead and matchpoint share against the other leads, single dummy (DD per deal) and,
    with an auction, realistic (the auction model's h_cond); plus how often an expert would choose it (lead head).
    With an auction the deals should fit it: that is up to the constraints."""
    t0 = time.time(); level, strain, dbl = DL.parse_contract(contract); dec = DL.parse_seat(declarer)
    leader = DL.LHO[dec]; h = DL.norm_hand(leader_hand)
    if len(DL.hand_cards(h)) != 13:
        raise DL.InputError(f'the leader needs 13 cards, not {len(DL.hand_cards(h))}')
    auc = DL.norm_auction(auction) if auction else None
    if auc is not None:
        if dealer is None:
            raise DL.InputError('with an auction the dealer is needed')
        dealer = DL.parse_seat(dealer, 'dealer'); ac = DL.auction_contract(auc, dealer)
        if ac is not None and (ac[0], ac[1], ac[3]) != (level, strain, dec):
            raise DL.InputError(f'the auction ends in {ac[0]}{ac[1]} by {ac[3]}, not {level}{strain} by {dec}')
    mc, ign = _model_cons(model_constraints, constraints)
    if auc is not None:                    # v10 reads what the calls showed, not the calls; with constraints: both
        mc = _with_auction(mc, auc, dealer)
    model = _pick(auc, model, mc)
    deals, tries = PLAY.sample({leader: DL.hand_cards(h)}, constraints, None, n, np.random.default_rng(seed), max_tries); t1 = time.time()
    base = dict(contract=f"{level}{strain.replace('N', 'NT')}{'X' * dbl}", declarer=dec, leader=leader, need=level + 6,
                n_requested=n, n_accepted=len(deals), n_tried=int(tries), auction=' '.join(auc) if auc else None)
    if not deals:
        return dict(base, seconds=round(time.time() - t0, 2), error='no deal satisfies the constraints')
    cases = _sim_cases(deals, level, strain, dbl, dec, vul, scoring, mc)
    if auc is not None:
        for c in cases: c['auction'], c['dealer'] = auc, dealer
    df = make_rows(cases); t2 = time.time()
    need = level + 6; dd = df['dd'].values.astype(int)
    ld = [{k: int(v) for k, v in (x.split(':') for x in s.split())} for s in df['lead_dd']]
    try:
        m = engine().model(model); P, Le, Q, held, ddl = m.run(df, after='all'); missing = None
    except FileNotFoundError as e:          # no weights yet: single dummy only
        m, P, Le, Q, ddl, missing = None, None, None, None, None, str(e)
    t3 = time.time()
    cards = DL.hand_cards(h); dd_by = {c: np.array([x[c] for x in ld]) for c in cards}
    groups = _group_leads(cards, dd_by)
    score = _score_vec(level, strain, dbl, df['decl_vul'].iloc[0] == 'vul')
    table, sd_best, re_best = _lead_rows(groups, need, score, dd_by, Le, Q if (m is not None and m.lead_mix) else None, ddl)
    rows = [dict(card=c, sd_beats=float((dd_by[c] < need).mean()), sd_tricks=float(dd_by[c].mean()),
                 p_expert=float(Le[:, DL.SUITS.index(c[0]) * 13 + DL.RANKS.index(c[1])].mean()) if Le is not None else None)
            for c in cards]
    pm = _tdists(P, dd)[:, need:].sum(1) if P is not None else None
    return dict(base, model=m.name if m else None, model_after_lead=_after_name(m) if m else None, model_missing=missing, leads=rows, lead_table=table, **_cons_out(m, mc, ign),
                sd_best=sd_best, re_best=re_best, realistic_per_lead=re_best is not None, scoring=scoring,
                p_make=float(pm.mean()) if pm is not None else None, dd_best_beats=float((dd < need).mean()),
                deals=_examples(deals, {leader}, dd, pm),
                seconds=round(time.time() - t0, 2), seconds_sampling=round(t1 - t0, 2), seconds_dd=round(t2 - t1, 2),
                seconds_model=round(t3 - t2, 2))


# ------------------------------------------------------------------ mode d: card by card
def _board(deal, contract, declarer):
    """A deal with all four hands, or only some of them ({seat: hand}; missing or empty seats are unknown)."""
    if isinstance(deal, str):
        hands = DL.deal_hands(deal)
    else:
        hands = {DL.parse_seat(k, 'hand'): DL.norm_hand(v) for k, v in (deal or {}).items() if v}
        DL.check_hands(hands, full=len(hands) == 4)
    level, strain, dbl = DL.parse_contract(contract)
    return hands, level, strain, DL.parse_seat(declarer)


def play_position(deal, contract, declarer, played=()):
    hands, level, strain, dec = _board(deal, contract, declarer)
    return PLAY.position(hands, level, strain, dec, [DL.norm_card(c) for c in played])


def play_position_sd(deal, contract, declarer, played=(), constraints=None, n=200, seed=None):
    hands, level, strain, dec = _board(deal, contract, declarer)
    return PLAY.position_sd(hands, level, strain, dec, [DL.norm_card(c) for c in played], constraints, n, seed)


# ------------------------------------------------------------------ mode e: bidding decisions
def _compare_options(T, S, need, takes=None):
    """T (L, n, 14): declarer's trick distribution per option and deal; S (L, n, 14): our score for each trick count;
    need (L, n): tricks the contract needs; takes: per option None, or for a conditional option the mask of deals on
    which the condition holds. Per option: made, tricks, score (mean, ours), imp against the best option (mean, with
    its standard error) and mp (matchpoint share against the other options); for a conditional option also both
    branches separately, each with its share of deals and the difference with every other option on those deals.
    pairs: the difference between every two options (IMPs per deal with standard error, and matchpoints). Two options
    are scored as independent within a deal: exact for double dummy, an approximation for realistic distributions."""
    from .engine import V3
    L, n, _ = T.shape
    M = np.zeros((L, L, n)); MP = np.zeros((L, L, n))
    for a in range(L):
        for b in range(L):
            D = S[a][:, :, None] - S[b][:, None, :]                       # (n, 14, 14): our score under a minus under b
            M[a, b] = np.einsum('ni,nij,nj->n', T[a], np.sign(D) * V3.imps(D), T[b])
            MP[a, b] = np.einsum('ni,nij,nj->n', T[a], (D > 0) + 0.5 * (D == 0), T[b])
    best = int(np.argmax(M.mean(axis=(1, 2)))) if L > 1 else 0
    idx = np.arange(14)
    se = lambda v: float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
    made_all = [(T[a] * (idx[None, :] >= need[a][:, None])).sum(-1) for a in range(L)]
    score_all = [(T[a] * S[a]).sum(-1) for a in range(L)]
    out = []
    for a in range(L):
        v = M[a, best]
        o = dict(made=float(made_all[a].mean()), tricks=float((T[a] * idx).sum(-1).mean()), score=float(score_all[a].mean()),
                 imp=float(v.mean()), imp_se=se(v), mp=float(np.delete(MP[a], a, axis=0).mean()) if L > 1 else None)
        if takes is not None and takes[a] is not None:
            o['branches'] = []
            for name, mask in (('ja', takes[a]), ('nee', ~takes[a])):
                k = int(mask.sum())
                o['branches'].append(dict(branch=name, share=k / n, n=k,
                    made=float(made_all[a][mask].mean()) if k else None, score=float(score_all[a][mask].mean()) if k else None,
                    vs=[None if b == a or not k else dict(imp=float(M[a, b][mask].mean()), imp_se=se(M[a, b][mask]),
                                                          mp=float(MP[a, b][mask].mean())) for b in range(L)]))
        out.append(o)
    pairs = dict(imp=M.mean(-1).tolist(), imp_se=[[se(M[a, b]) for b in range(L)] for a in range(L)], mp=MP.mean(-1).tolist())
    return out, best, pairs


def _pair_imps(Ta, Sa, Tb, Sb):
    """Per deal: IMPs option a wins on option b (both (n, 14) distributions and score vectors), and its MP share."""
    from .engine import V3
    D = Sa[:, :, None] - Sb[:, None, :]
    return (np.einsum('ni,nij,nj->n', Ta, np.sign(D) * V3.imps(D), Tb),
            np.einsum('ni,nij,nj->n', Ta, (D > 0) + 0.5 * (D == 0), Tb))


def _thresholds(a, F, spec, Tk, _unused, others):
    """For a conditional option whose condition has a point range: what if the condition started at another number of
    points? Tk/Sk: (T, S) per deal for the two branches; others: {b: (T, S)} of the other options. Per minimum t:
    the share of deals where the condition holds and the mean IMPs (and MP share) against every other option."""
    lo, hi = (spec.get('hcp') or [0, 37])[:2]
    rest = {k: v for k, v in spec.items() if k != 'hcp'}
    base = CN_clause(F, rest) & (F.hcp <= hi)
    pts = F.hcp
    ts = list(range(max(0, int(pts.min())), int(min(pts.max(), hi)) + 2))
    out = dict(ts=ts, current=int(lo), share=[], imp={}, imp_se={}, mp={})
    (T1, S1), (T2, S2) = Tk
    for t in ts:
        take = base & (pts >= t)
        Ta = np.where(take[:, None], T1, T2); Sa = np.where(take[:, None], S1, S2)
        out['share'].append(float(take.mean()))
        for b, (Tb, Sb) in others.items():
            m, mp = _pair_imps(Ta, Sa, Tb, Sb)
            out['imp'].setdefault(b, []).append(float(m.mean()))
            out['imp_se'].setdefault(b, []).append(float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else None)
            out['mp'].setdefault(b, []).append(float(mp.mean()))
    return out


def CN_clause(F, spec):
    from . import constraints as CN
    return CN.clause(F, CN.normalize(spec) or {})


def _option_branches(opt):
    """An option is one contract {'contract': '4S', 'declarer': 'S'} or a choice that depends on a hand:
    {'cond': {'seat': 'N', 'spec': {...hand spec...}}, 'then': {contract}, 'else': {contract}}."""
    if opt.get('cond'):
        return [opt['then'], opt['else']]
    return [opt]


def _branch_key(br, dealer, base=None):
    """(level, strain, dbl, declarer, auction, constraints) of one contract of an option. With constraints per hand
    ({'seats': {'N': {'hcp': [15, 17], 'len': {'S': [2, 4]}}, ...}}, what the bidding showed) the realistic numbers
    come from v10, which reads only those. Else, with an auction ('1N P 3N', from the dealer on), from the auction
    model: what the defenders know from the bidding counts."""
    from .constraints import model_cons
    cons = model_cons(base, br.get('constraints'))[0]       # what is known of the dealt hands counts too
    cons = json.dumps(cons, sort_keys=True) if cons else None
    level, strain, dbl = DL.parse_contract(br['contract']); dec = DL.parse_seat(br['declarer'])
    auc = DL.norm_auction(br.get('auction')) if br.get('auction') else None
    if auc is not None:
        if dealer is None:
            raise DL.InputError('with an auction per option the dealer is needed')
        ac = DL.auction_contract(auc, dealer)
        if ac is None or (ac[0], ac[1], ac[2], ac[3]) != (level, strain, dbl, dec):
            raise DL.InputError(f"the auction '{auc}' does not end in {br['contract']} by {dec}")
    return (level, strain, dbl, dec, auc, cons)


def bidding(known_hands, options, constraints=None, n=300, vul='none', scoring='IMPs', side=None, seed=None,
            realistic=True, trick_table=False, max_tries=2_000_000, dealer=None):
    """Mode e, bidding decisions: one or more hands known, the others dealt within the constraints, and two or more
    options to compare (contracts, doubled or not, or an invitation that partner accepts with a given hand). Per
    option, from `side`'s point of view (default the side of the first known hand): how often the contract makes, mean
    tricks, mean score, IMPs against the best option and matchpoints against the others, as a DD simulation (DD per deal)
    and, if `realistic`, with the no-auction model. A contract may carry its own auction ('auction', from `dealer` on):
    its realistic numbers then come from the auction model, so that options reached by different auctions can differ
    in what the defenders know. Also the DD trick table per strain and declarer.

    `vul` and `scoring` may be lists: every combination is computed on the same deals, with the dealing, the DD and the
    model features shared; the first combination is the top level of the result and all of them are in 'variants'."""
    from . import constraints as CN
    from .engine import V
    t0 = time.time()
    known = _known(known_hands)
    if not known:
        raise DL.InputError('enter at least one hand')
    if not options or len(options) < 1:
        raise DL.InputError('give at least one option')
    side = (side or ('NS' if next(iter(known)) in 'NS' else 'EW')).upper()
    dealer = DL.parse_seat(dealer, 'dealer') if dealer else None
    branch_keys = [[_branch_key(br, dealer, constraints) for br in _option_branches(opt)] for opt in options]     # checks the auctions first
    fixed = {s: DL.hand_cards(h) for s, h in known.items()}
    deals, tries = PLAY.sample(fixed, constraints, None, n, np.random.default_rng(seed), max_tries); t1 = time.time()
    base = dict(side=side, n_requested=n, n_accepted=len(deals), n_tried=int(tries), scoring=scoring)
    if not deals:
        return dict(base, seconds=round(time.time() - t0, 2), error='no deal satisfies the constraints')
    nd = len(deals)
    vuls = [vul] if isinstance(vul, str) else list(vul)
    scorings = [scoring] if isinstance(scoring, str) else list(scoring)
    combos = [(v, s) for v in vuls for s in scorings]
    for v, s in combos:
        DL.vul_code(v); DL.scoring_code(s)                  # bad values fail before the long part

    # every distinct contract once
    keys, parsed = [], {}
    for ks_ in branch_keys:
        for k in ks_:
            if k not in parsed:
                parsed[k] = None; keys.append(k)
    # DD once per strain and declarer: the lead table gives declarer's tricks and what the model needs
    lt = {sd_: lead_tables_for(deals, sd_[1], sd_[0]) for sd_ in dict.fromkeys((k[1], k[3]) for k in keys)}
    dd = {k: np.array([x[0] for x in lt[(k[1], k[3])]]) for k in keys}
    tables = dds_tables(deals) if trick_table else None; t2 = time.time()

    # realistic: per contract the model and what it reads; contracts the model sees the same way (e.g. 3NT reached
    # directly and 3NT after an accepted invitation, when the deal constraints rule and the calls do not count) are
    # computed once, and all contracts and variants of one model go through one model run (shared DD and caches)
    re_by, model_name, missing = {c: {} for c in combos}, None, None
    if realistic:
        try:
            names, plan, eff_of = [], {}, {}
            for k in keys:
                level, strain, dbl, dec, auc, cons = k
                m = None
                if cons is not None:
                    cons = json.loads(cons)
                    if auc is not None: cons = _with_auction(cons, auc, dealer)     # plus what the calls showed
                    m = engine().model('cons'); auc = None           # v10: the constraints, never the calls
                elif auc is not None:                   # v10 with what the calls showed (bidcons.py), never the calls
                    cons = _auction_cons(auc, dealer)
                    if cons is not None:
                        m = engine().model('cons'); auc = None
                    else:
                        try:
                            m = engine().model(_pick(auc, None))        # the auction shows nothing: the same model without it
                        except FileNotFoundError:
                            auc = None
                if m is None:
                    m = engine().model('no_auction')
                if m.name not in names: names.append(m.name)
                ek = (level, strain, dbl, dec, auc, json.dumps(cons, sort_keys=True) if cons is not None else None, m.name)
                eff_of[k] = ek
                plan.setdefault(ek, (m, auc, cons))
            by_model = {}
            for ek, (m, auc, cons) in plan.items():
                by_model.setdefault(m.name, (m, []))[1].append((ek, auc, cons))
            variants = [(DL.vul_code(v), DL.scoring_code(s)) for v, s in combos]
            got = {}
            for m, todo in by_model.values():
                per = max(1, BID_MAX_ROWS // max(1, nd))         # bounded memory: whole contracts per model run
                for j0 in range(0, len(todo), per):
                    cases, spans = [], []
                    for ek, auc, cons in todo[j0:j0 + per]:
                        level, strain, dbl, dec = ek[:4]; need = level + 6; a = len(cases)
                        for h, (d0, ld) in zip(deals, lt[(strain, dec)]):
                            cases.append(dict(hands=h, level=level, strain=strain, dbl=dbl, declarer=dec, vul=variants[0][0],
                                              scoring=variants[0][1], auction=auc, dealer=dealer if auc else None, dd=d0,
                                              constraints=cons,
                                              leads_beating=sum(1 for x in ld.values() if x < need),
                                              lead_dd=' '.join(f'{c_}:{x}' for c_, x in ld.items())))
                        spans.append((ek, a, len(cases)))
                    df = make_rows(cases); ddv = df['dd'].values.astype(int)
                    Ps = m.run_variants(df, variants) if len(variants) > 1 and hasattr(m, 'run_variants') else [m.run(df)[0]]
                    for c, P in zip(combos, Ps):
                        for ek, a, b in spans:
                            got[(ek, c)] = _tdists(P[a:b], ddv[a:b])
            for c in combos:
                re_by[c] = {k: got[(eff_of[k], c)] for k in keys}
            model_name = ' + '.join(names)
        except FileNotFoundError as e:
            missing = str(e)
    t3 = time.time()

    tt = {seat: {st_: [float(np.mean([t[st_][seat] >= k for t in tables])) for k in range(14)] for st_ in 'NSHDC'}
          for seat in 'NESW'} if tables else None
    out = [dict(vul=v, scoring=s, **_bid_compare(options, branch_keys, deals, dd, re_by[(v, s)], v, side))
           for v, s in combos]
    res = dict(base, **out[0], model=model_name, model_missing=missing, trick_table=tt,
               seconds=round(time.time() - t0, 2), seconds_sampling=round(t1 - t0, 2), seconds_dd=round(t2 - t1, 2),
               seconds_model=round(t3 - t2, 2))
    if len(out) > 1:
        res['variants'] = out          # every vulnerability and scoring asked, on the same deals (the first is also at the top)
    return res


BID_MAX_ROWS = int(os.environ.get('RDD_BID_MAX_ROWS', 24000))


def _bid_compare(options, branch_keys, deals, dd, re_T, vul, side):
    """The comparison for one vulnerability: per deal the branch of each option, the scores, the statistics, the
    pairs and the what-if for point thresholds."""
    from . import constraints as CN
    from .engine import V
    nd = len(deals); vcode = DL.vul_code(vul)
    def our_scores(k):
        level, strain, dbl, dec = k[:4]
        sc = np.array([V3_score(level, strain, dbl, V.decl_vul(vcode, dec) == 'vul', t) for t in range(14)], float)
        return sc if (dec in side) else -sc
    sc = {k: our_scores(k) for ks in branch_keys for k in ks}

    # options: per deal the branch, then the comparison
    rows, Tdd, Tre, S, NEED, TAKES, COND = [], [], [], [], [], [], []
    for opt, ks in zip(options, branch_keys):
        if opt.get('cond'):
            seat = DL.parse_seat(opt['cond']['seat']); spec = CN.normalize(opt['cond'].get('spec')) or {}
            H = np.zeros((nd, 52), bool)
            for i, h in enumerate(deals):
                H[i, [CN.card_ix(c) for c in DL.hand_cards(h[seat])]] = True
            F = CN.Feats(H); take = CN.clause(F, spec)
            COND.append((len(rows), F, opt['cond'].get('spec') or {}))
        else:
            take = np.ones(nd, bool)
        TAKES.append(take if opt.get('cond') else None)
        pick = lambda a, b: np.where(take[:, None], a, b) if len(ks) > 1 else a
        k1, k2 = ks[0], ks[-1]
        rows_k = (k1, k2)
        Tdd.append(pick(_onehot(dd[k1]), _onehot(dd[k2])))
        S.append(pick(np.broadcast_to(sc[k1], (nd, 14)), np.broadcast_to(sc[k2], (nd, 14))))
        NEED.append(np.where(take, k1[0] + 6, k2[0] + 6))
        if re_T:
            Tre.append(pick(re_T[k1], re_T[k2]))
        rows.append(dict(_k=rows_k, label=opt.get('label'), cond=bool(opt.get('cond')), share_then=float(take.mean()),
                         cond_seat=DL.parse_seat(opt['cond']['seat']) if opt.get('cond') else None,
                         contracts=[dict(contract=f"{k[0]}{k[1].replace('N', 'NT')}{'X' * k[2]}", declarer=k[3], auction=k[4],
                                             constraints=json.loads(k[5]) if k[5] else None) for k in ks]))
    S = np.stack(S); NEED = np.stack(NEED)
    dd_stats, dd_best, dd_pairs = _compare_options(np.stack(Tdd), S, NEED, TAKES)
    re_stats, re_best, re_pairs = _compare_options(np.stack(Tre), S, NEED, TAKES) if Tre else (None, None, None)
    for i, r in enumerate(rows):
        r['sd'] = dd_stats[i]; r['re'] = re_stats[i] if re_stats else None
        r['sd']['dist'] = {int(t): float(x) for t, x in enumerate(np.stack(Tdd)[i].mean(0)) if x > 5e-4}
        if Tre:
            r['re']['dist'] = {int(t): float(x) for t, x in enumerate(Tre[i].mean(0)) if x > 5e-4}

    # what-if for the point threshold of each conditional option with a point range
    Tdd_s = np.stack(Tdd)
    for a, F, spec in COND:
        if 'hcp' not in (spec or {}):
            continue
        k1, k2 = rows[a]['_k']
        br = lambda Tsrc, k: (Tsrc[k], np.broadcast_to(sc[k], (nd, 14)))
        dd_src = {k: _onehot(dd[k]) for k in (k1, k2)}
        others = {b: (Tdd_s[b], S[b]) for b in range(len(rows)) if b != a}
        rows[a]['threshold'] = dict(sd=_thresholds(a, F, spec, (br(dd_src, k1), br(dd_src, k2)), None, others))
        if re_T:
            others_re = {b: (Tre[b], S[b]) for b in range(len(rows)) if b != a}
            rows[a]['threshold']['re'] = _thresholds(a, F, spec, (br(re_T, k1), br(re_T, k2)), None, others_re)
    for r in rows:
        r.pop('_k', None)
    return dict(options=rows, sd_best=dd_best, re_best=re_best, sd_pairs=dd_pairs, re_pairs=re_pairs, realistic=bool(re_stats))


def dds_tables(deals):
    from . import dds
    return dds.dd_tables(deals)


def lead_tables_for(deals, dec, strain):
    from . import dds
    return dds.lead_tables([(h, dec, strain) for h in deals])


def V3_score(level, strain, dbl, vul, tricks):
    from .engine import V3
    return V3.dup_score(level, strain, dbl, vul, tricks)
