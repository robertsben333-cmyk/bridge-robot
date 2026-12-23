"""The questions behind the numbers: what the pop-ups of the page ask (web/app.html, web/src/vragen.js).

The four main analyses give a chance. These functions give the deals behind it, so that the page can answer questions
like "what does it depend on" and "with which hand of partner is this good":

  contracts   one or more contracts on the same deals: per deal the double dummy tricks, the model's chance and score
  best        two or four hands known: every strain, declarer and sensible level, ranked by expected score
  leads       the opening leader's view: per deal what every lead does
  count       card by card: the hidden hands that fit the play so far, weighted by how likely the defenders' cards were
  course      a deal that was played: per card the double dummy cost and the chance after it

Per-deal answers go to the page as short lists; the page does the grouping (which card with whom, how a suit breaks),
because the user keeps adding conditions there and every step should be instant.
Everything is computed with the functions of api.py, options.py and fastplay.py; no model or weight of its own.
"""
import time
from typing import Dict, List, Optional
import numpy as np

from . import deal as DL, play as PLAY, constraints as CON, progress
from . import api

SEATS = DL.SEATS
R3 = lambda a: [round(float(x), 3) for x in a]


def _deals(known, constraints, n, seed, max_tries=2_000_000):
    if len(known) == 4: return [{s: known[s] for s in SEATS}], 1
    deals, tries = PLAY.sample({s: DL.hand_cards(h) for s, h in known.items()}, constraints, None, n, np.random.default_rng(seed), max_tries)
    if not deals: raise DL.InputError(f'geen enkele deal voldoet aan de eisen ({tries} geschud); maak de eisen ruimer')
    return deals, tries


def _parse(x):
    level, strain, dbl = DL.parse_contract(x['contract']); return level, strain, dbl, DL.parse_seat(x['declarer'])


def _rows(deals, keys, lt, vul, scoring, mc):
    """T (contracts, deals, 14): the model's trick chances for every (level, strain, dbl, declarer) in keys; lt: the lead
    tables per (strain, declarer)."""
    m = api.engine().model('cons' if mc else 'no_auction'); nd = len(deals); out = []
    per = max(1, api.BID_MAX_ROWS // nd); names = m.name
    for a in range(0, len(keys), per):
        cases = []
        for level, strain, dbl, dec in keys[a:a + per]:
            need = level + 6
            for h, (d0, ld) in zip(deals, lt[(strain, dec)]):
                cases.append(dict(hands=h, level=level, strain=strain, dbl=dbl, declarer=dec, vul=DL.vul_code(vul), scoring=DL.scoring_code(scoring),
                                  auction=None, dealer=None, constraints=mc, dd=d0, leads_beating=sum(1 for x in ld.values() if x < need),
                                  lead_dd=' '.join(f'{c}:{x}' for c, x in ld.items())))
        progress.report('model', a, len(keys)); df = api.make_rows(cases)
        T = api._tdists(m.run(df)[0], df['dd'].values.astype(int)); out.append(T.reshape(-1, nd, 14))
    return np.concatenate(out), names


def _vul_of(dec, vul): return vul == 'both' or (vul != 'none' and dec in vul)


def contracts(known_hands, contracts, constraints=None, model_constraints=None, n=500, vul='none', scoring='IMPs', seed=None):
    """Per deal and per contract: double dummy tricks, the model's chance of making, and the expected score for the side of
    the first known hand. hands: the hidden hands per deal."""
    t0 = time.time(); known = api._known(known_hands)
    if not known: raise DL.InputError('vul minstens één hand in')
    side = 'NS' if next(iter(known)) in 'NS' else 'EW'; keys = [_parse(x) for x in contracts]
    deals, tries = _deals(known, constraints, n, seed); mc, _ = api._model_cons(model_constraints, constraints)
    lt = {}
    for i, k in enumerate(dict.fromkeys((k[1], k[3]) for k in keys)):
        progress.report('double dummy', i, len(keys)); lt[k] = api.lead_tables_for(deals, k[1], k[0])
    uniq = list(dict.fromkeys(keys)); T, model = _rows(deals, uniq, lt, vul, scoring, mc); idx = np.arange(14); out = []
    for k in keys:
        level, strain, dbl, dec = k; t = T[uniq.index(k)]; S = api._score_vec(level, strain, dbl, _vul_of(dec, vul)); sg = 1 if dec in side else -1
        dd = np.array([x[0] for x in lt[(strain, dec)]])
        out.append(dict(contract=f"{level}{strain.replace('N', 'NT')}{'X' * dbl}", declarer=dec, need=level + 6, dd=[int(x) for x in dd],
                        p=R3(t[:, level + 6:].sum(1)), score=[int(round(x)) for x in sg * (t @ S)], ddscore=[int(x) for x in sg * S[dd]], tricks=R3(t @ idx)))
    # per pair of contracts and per deal what the first wins on the second for the side: IMPs, or the matchpoint share above half
    pairs = {}; tb = [T[uniq.index(k)] for k in keys]
    sc = [np.tile((1 if k[3] in side else -1) * api._score_vec(k[0], k[1], k[2], _vul_of(k[3], vul)), (len(deals), 1)) for k in keys]
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            imp, mp = api._pair_imps(tb[a], sc[a], tb[b], sc[b]); pairs[f'{a}-{b}'] = R3(imp if scoring == 'IMPs' else mp - 0.5)
    return dict(side=side, model=model, n_accepted=len(deals), n_tried=int(tries), contracts=out, pairs=pairs, scoring=scoring,
                hands=[{s: d[s] for s in SEATS if s not in known} for d in deals], seconds=round(time.time() - t0, 1))


def best(known_hands, contract, declarer, constraints=None, model_constraints=None, n=200, vul='none', scoring='IMPs', seed=None):
    """Was there a better contract? Every strain, both declarers of the side (both sides when all hands are known) and every
    level that can be right, with the model's chance, the expected score for the side and the IMPs against the contract
    that was played, on the same deals."""
    t0 = time.time(); known = api._known(known_hands); base = _parse(dict(contract=contract, declarer=declarer))
    if len(known) not in (2, 4): raise DL.InputError('hiervoor zijn twee of vier handen nodig')
    sides = [('N', 'S'), ('E', 'W')] if len(known) == 4 else [tuple(sorted(known, key=SEATS.index))]
    if len(known) == 2 and DL.PARTNER[sides[0][0]] != sides[0][1]: raise DL.InputError('de twee bekende handen moeten partners zijn')
    if base[3] not in [x for s in sides for x in s]: raise DL.InputError('de leider hoort bij de bekende handen')
    deals, tries = _deals(known, constraints, n, seed); mc, _ = api._model_cons(model_constraints, constraints)
    from . import dds
    progress.report('double dummy: alle contracten', None, None); tabs = dds.dd_tables(deals); keys, ddm, top = [], {}, {}
    for s in sides:                           # what each strain, declarer and level is worth double dummy
        for d in s:
            for st in 'CDHSN':
                t = np.array([x[st][d] for x in tabs]); v = _vul_of(d, vul); ddm[(st, d)] = float(t.mean())
                sc = {L: float(api._score_vec(L, st, 0, v)[t].mean()) for L in range(1, 8)}; top[(st, d)] = (max(sc.values()), t)
    for s in sides:                           # the model only looks at what can be right: at most 150 points under the best of that side
        lim = max(top[(st, d)][0] for d in s for st in 'CDHSN') - 150; own = base[3] in s
        for d in s:
            for st in 'CDHSN':
                if top[(st, d)][0] < lim and not (own and st == base[1]): continue
                m = ddm[(st, d)]
                for L in range(1, 8):
                    low = L + 6 > m + 0.6     # the other side goes down doubled: is that cheaper than letting them play?
                    if (m - 2.6 <= L + 6 <= m + 1.2 or (L == 1 and 5.5 <= m < 7.6)) if own else ((L, 'CDHSN'.index(st)) > (base[0], 'CDHSN'.index(base[1])) and L + 6 <= m + 4.6): keys.append((L, st, 0 if own or not low else 1, d))
    if base not in keys: keys.append(base)
    lt = {}
    for i, k in enumerate(dict.fromkeys((k[1], k[3]) for k in keys)):
        progress.report('double dummy: uitkomsten', i, None); lt[k] = api.lead_tables_for(deals, k[1], k[0])
    T, model = _rows(deals, keys, lt, vul, scoring, mc); b = keys.index(base); out = []
    sb = api._score_vec(base[0], base[1], base[2], _vul_of(base[3], vul)); mine = base[3]
    for k, t in zip(keys, T):
        S = api._score_vec(k[0], k[1], k[2], _vul_of(k[3], vul)); dd = np.array([x[0] for x in lt[(k[1], k[3])]]); same = k[3] in (mine, DL.PARTNER[mine])
        imp, mp = api._pair_imps(t, np.tile(S if same else -S, (len(t), 1)), T[b], np.tile(sb, (len(t), 1)))
        out.append(dict(contract=f"{k[0]}{k[1].replace('N', 'NT')}{'X' * k[2]}", declarer=k[3], level=k[0], strain=k[1], dbl=k[2], played=k == base, same_side=same,
                        made=float(t[:, k[0] + 6:].sum(1).mean()), tricks=float((t @ np.arange(14)).mean()), dd_made=float((dd >= k[0] + 6).mean()), dd=float(dd.mean()),
                        score=float((t @ S).mean()), imp=float(imp.mean()), mp=float(mp.mean())))
    return dict(model=model, n_accepted=len(deals), n_tried=int(tries), contracts=out, seconds=round(time.time() - t0, 1),
                table={d: {st: round(ddm[(st, d)], 1) for st in 'NSHDC'} for s in sides for d in s})


def leads(leader_hand, contract, declarer, constraints=None, model_constraints=None, n=500, vul='none', scoring='IMPs', seed=None, auction=None, dealer=None):
    """The opening leader's view: per deal and per lead the double dummy tricks of declarer and the model's chance that the
    contract goes down (after the lead: v10.3 averaged with Vkaart 3, as in lead_analysis)."""
    t0 = time.time(); level, strain, dbl, dec = _parse(dict(contract=contract, declarer=declarer)); leader = DL.LHO[dec]; h = DL.norm_hand(leader_hand)
    if len(DL.hand_cards(h)) != 13: raise DL.InputError('de uitkomer heeft 13 kaarten nodig')
    mc, _ = api._model_cons(model_constraints, constraints)
    if auction: mc = api._with_auction(mc, DL.norm_auction(auction), DL.parse_seat(dealer, 'dealer'))
    deals, tries = _deals({leader: h}, constraints, n, seed); need = level + 6
    df = api.make_rows(api._sim_cases(deals, level, strain, dbl, dec, vul, scoring, mc)); m = api.engine().model('cons' if mc else 'no_auction')
    P, Le, Q, held, ddl = m.run(df, after='all'); ld = [{k: int(v) for k, v in (x.split(':') for x in s.split())} for s in df['lead_dd']]
    cards = DL.hand_cards(h); dd_by = {c: np.array([x[c] for x in ld]) for c in cards}; out = []
    for g in api._group_leads(cards, dd_by):
        js = [DL.SUITS.index(c[0]) * 13 + DL.RANKS.index(c[1]) for c in g]
        p = np.mean([api._tdists(Q[:, j], ddl[:, j])[:, need:].sum(1) for j in js], axis=0)
        out.append(dict(cards=g, dd=[int(x) for x in dd_by[g[0]]], down=R3(1 - p), p_expert=float(sum(Le[:, j].mean() for j in js))))
    return dict(leader=leader, need=need, model=m.name, n_accepted=len(deals), n_tried=int(tries), leads=out,
                hands=[{s: d[s] for s in SEATS if s != leader} for d in deals], seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------ card by card
def _board(hands, contract, declarer, played, constraints, auction, dealer, vul, scoring):
    """The parts of options.evaluate_spec that both questions need: the module rdd_play, the network and the spec."""
    from . import options as O
    R = O._rdd_play(); net, lab = O.load(); level, strain, dbl, dec = _parse(dict(contract=contract, declarer=declarer))
    sp = dict(hands=hands, declarer=dec, contract=f'{level}{strain}', dbl=dbl, vul=vul or 'none', scoring=scoring or 'IMPs', dealer=(dealer or 'N') if auction else 'N',
              auction=DL.norm_auction(auction) if auction else None, played=played, constraints=constraints or {})
    return R, net, lab, sp, level, strain, dec


def _features(R, sp, lay, strain, lab):
    from . import options as O, vkaart as VK, fastplay as FP
    df = FP.board_rows(R, lay, sp, strain)
    if O._loaded[1] is None: return R.static_features(df, lab)
    ext = api._auction_cons(sp['auction'], sp.get('dealer')) if sp.get('auction') else None
    return VK.static_features(R.static_features, sp.get('constraints'), ext)(df, lab)


def count(known_hands, contract, declarer, played, constraints=None, n=300, seed=0, vul='none', scoring='IMPs', auction=None, dealer=None):
    """The hidden hands from the view of the player who decides now: layouts that fit the eisen and the play so far, each
    with its weight (how likely the hidden players would have played these cards from those hands, by Vkaart's card
    choice, as in fastplay.evaluate). Without played cards every weight is equal."""
    import torch, torch.nn.functional as Fn
    from . import options as O, dds, fastplay as FP
    t0 = time.time(); hands = {DL.parse_seat(k, 'hand'): DL.norm_hand(v) for k, v in known_hands.items() if v}; played = [DL.norm_card(c) for c in played or []]
    level, strain, dbl, dec = _parse(dict(contract=contract, declarer=declarer)); st = PLAY.replay(hands, dec, strain, played); viewer, sees = PLAY.viewer_of(st, dec, played)
    if not all(s in hands for s in sees): raise DL.InputError(f'de hand van wie beslist ({viewer}) en de dummy moeten bekend zijn')
    hidden = [s for s in SEATS if s not in sees]; specs, pairs = CON.parse_deal_spec(constraints)
    cons = {'seats': {s: v for s, v in specs.items() if s in hidden}, 'pairs': pairs}
    fixed = {s: (DL.hand_cards(hands[s]) if s in sees else list(st['played_by'][s])) for s in SEATS}
    deals, tries = PLAY.sample(fixed, cons if cons['seats'] or pairs else None, {s: st['voids'][s] for s in hidden}, n, np.random.default_rng(seed))
    if not deals: raise DL.InputError('geen verdeling past bij de eisen en het spel tot nu toe')
    lay = [{s: DL.hand_cards(d[s]) for s in SEATS} for d in deals]; N = len(lay); logw = np.zeros(N)
    simple, _ = O._split_constraints(constraints, hidden)
    R, net, lab, sp, *_ = _board({s: (hands[s] if s in sees else '') for s in SEATS}, contract, declarer, played, simple, auction, dealer, vul, scoring)
    trump = strain if strain in R.SUITS else None; side = {dec, R.PARTNER[dec]}; rel = {dec: 0, R.LHO[dec]: 1, R.PARTNER[dec]: 2, R.LHO[R.PARTNER[dec]]: 3}
    seats, _, _ = R.history_seats(played, R.LHO[dec], trump); steps = []
    for q, c in enumerate(played):
        if seats[q] not in hidden: continue
        sub = played[:q]; _, w_, mv = R.history_seats(sub, R.LHO[dec], trump); gone = {R.CI[x] for x in sub}; legal = np.zeros((N, 52), bool)
        for i in range(N):
            mine = [R.CI[x] for x in lay[i][mv] if R.CI[x] not in gone]
            if q % 4: led = played[q // 4 * 4][0]; mine = [x for x in mine if R.CARDS[x][0] == led] or mine
            legal[i, mine] = True
        rows = np.where(legal.sum(1) > 1)[0]
        if len(rows): steps.append((q, sub, w_, mv, sum(w in side for w in w_), legal, rows))
    if steps:
        progress.report('kenmerken', None, None); S, C, AC, AS, own = _features(R, sp, lay, strain, lab)
        best = [max(r.values()) for r in dds.solve([FP._position(R, lay[i], dec, strain, trump, sub) for q, sub, w_, mv, wn, legal, rows in steps for i in rows], solutions=1, label='double dummy: weging')]; o = 0
        for k, (q, sub, w_, mv, wn, legal, rows) in enumerate(steps):
            progress.report('model: weging', k, len(steps)); rem = 13 - len(w_); b = best[o:o + len(rows)]; o += len(rows)
            xs, xc = R.state_inputs(S[rows], C[rows], own[rows], sub, np.array([wn + (x if mv in side else rem - x) for x in b], float), level + 6, wn, rel[mv])
            with torch.no_grad(): pol = (net(xs, xc, torch.from_numpy(AC[rows].astype(np.int64)), torch.from_numpy(AS[rows].astype(np.int64))) if net.auction else net(xs, xc))[1]
            pr = Fn.softmax(pol.masked_fill(~torch.from_numpy(legal[rows]), -1e9), -1).numpy()[:, R.CI[played[q]]]; logw[rows] += np.log(np.clip(pr, 1e-6, 1))
    w = np.exp(logw - logw.max()); w /= w.sum()
    return dict(viewer=viewer, sees=sees, hidden=hidden, played_by={s: st['played_by'][s] for s in hidden}, n_accepted=N, n_tried=int(tries), ess=round(float(1 / (w ** 2).sum()), 1),
                w=[round(float(x) * N, 4) for x in w], hands=[{s: d[s] for s in hidden} for d in deals], seconds=round(time.time() - t0, 1))


def course(deal, contract, declarer, played, vul='none', scoring='IMPs', auction=None, dealer=None):
    """A deal that was played: for the start and after every card declarer's double dummy tricks and the chance that the
    contract makes from there between experts (Vkaart), and per card what it cost double dummy and what was better."""
    import torch, torch.nn.functional as Fn
    from . import dds, fastplay as FP
    t0 = time.time(); hands = DL.parse_deal(deal) if hasattr(DL, 'parse_deal') and isinstance(deal, str) else {DL.parse_seat(k, 'hand'): DL.norm_hand(v) for k, v in deal.items()}
    DL.check_hands(hands, full=True); played = [DL.norm_card(c) for c in played]
    if not played: raise DL.InputError('er zijn nog geen kaarten gespeeld')
    level, strain, dbl, dec = _parse(dict(contract=contract, declarer=declarer)); need = level + 6; PLAY.replay(hands, dec, strain, played)
    R, net, lab, sp, *_ = _board({s: hands[s] for s in SEATS}, contract, declarer, played, None, auction, dealer, vul, scoring)
    trump = strain if strain in R.SUITS else None; side = {dec, R.PARTNER[dec]}; rel = {dec: 0, R.LHO[dec]: 1, R.PARTNER[dec]: 2, R.LHO[R.PARTNER[dec]]: 3}
    lay = {s: DL.hand_cards(hands[s]) for s in SEATS}; last = min(len(played), 51); res = dds.solve([FP._position(R, lay, dec, strain, trump, played[:p]) for p in range(last + 1)])
    S, C, AC, AS, own = _features(R, sp, [lay], strain, lab); out = []; dd = []; movers = []
    for p in range(last + 1):
        _, w_, mv = R.history_seats(played[:p], R.LHO[dec], trump); wn = sum(x in side for x in w_); rem = 13 - len(w_); movers.append((mv, wn, rem))
        dd.append({c: wn + (x if mv in side else rem - x) for c, x in res[p].items()})
    now = [max(d.values()) if mv in side else min(d.values()) for d, (mv, _, _) in zip(dd, movers)]; pm = []
    for p in range(last + 1):
        mv, wn, _ = movers[p]; xs, xc = R.state_inputs(S, C, own, played[:p], np.array([now[p]], float), need, wn, rel[mv])
        with torch.no_grad(): r = (net(xs, xc, torch.from_numpy(AC.astype(np.int64)), torch.from_numpy(AS.astype(np.int64))) if net.auction else net(xs, xc))[0]
        P = Fn.softmax(r, -1).numpy()[0]; pm.append(float(P[(now[p] + np.arange(-3, 4)) >= need].sum()))
    for q in range(min(len(played), last)):
        mv = movers[q][0]; after = dd[q].get(played[q], now[q + 1] if q + 1 <= last else now[q]); cost = (now[q] - after) if mv in side else (after - now[q])
        out.append(dict(card=played[q], seat=mv, trick=q // 4 + 1, cost=int(cost), dd=int(after), p=round(pm[q + 1], 3), p_before=round(pm[q], 3),
                        better=[c for c, v in dd[q].items() if v == now[q]] if cost > 0 else []))
    return dict(need=need, start=dict(dd=int(now[0]), p=round(pm[0], 3)), cards=out, seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------ routes
def routes(app, run):
    """POST /api/vraag/<question>, streamed as the other analyses (server._run)."""
    from pydantic import BaseModel

    class Vraag(BaseModel):
        known_hands: Optional[Dict[str, str]] = None
        leader_hand: Optional[str] = None
        contract: Optional[str] = None
        declarer: Optional[str] = None
        contracts: Optional[List[dict]] = None
        played: Optional[List[str]] = None
        constraints: Optional[dict] = None
        model_constraints: Optional[dict] = None
        n: int = 500
        seed: Optional[int] = None
        vul: str = 'none'
        scoring: str = 'IMPs'
        auction: Optional[str] = None
        dealer: Optional[str] = None

    use = {'contracten': (contracts, 'known_hands contracts constraints model_constraints n vul scoring seed'),
           'beste': (best, 'known_hands contract declarer constraints model_constraints n vul scoring seed'),
           'uitkomst': (leads, 'leader_hand contract declarer constraints model_constraints n vul scoring seed auction dealer'),
           'telling': (count, 'known_hands contract declarer played constraints n vul scoring auction dealer'),
           'verloop': (course, 'known_hands contract declarer played vul scoring auction dealer')}

    def make(name, f, keys):
        def route(v: Vraag, stream: int = 0):
            kw = {k: getattr(v, k) for k in keys.split()}
            if name == 'verloop': kw['deal'] = kw.pop('known_hands')
            return run('vraag', f, kw, stream)
        app.post(f'/api/vraag/{name}')(route)
    for name, (f, keys) in use.items(): make(name, f, keys)
