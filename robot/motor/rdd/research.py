"""Research layer for LLM clients (the MCP server in mcp_server.py) and for Python: compact results, a run log,
background jobs, a constraint checker and study tools.

Everything here calls the same functions as the web app (api.py, options.py); nothing in the app changes.

  run(tool, **args)        one analysis: checks the input, runs it, logs it, returns a compact summary with a run_id
  JOBS.submit(tool, args)  the same in the background (one job at a time; the laptop has no cores to spare)
  lead_study(...)          opening leads over many leader hands at once, grouped into lead classes
  check_constraints(...)   normalised constraints, acceptance rate and example hands, before a long run

Every run is written to runs/<run_id>.json (full result) and one line in runs/runs.jsonl (args, models, headline),
with the seed, so a number in a report can be traced and reproduced.
"""
import json, os, random, threading, time, traceback, uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import api, deal as DL, play as PLAY, constraints as CN
from .engine import make_rows

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.environ.get('RDD_RUNS', os.path.join(ROOT, 'runs'))
LIBRARY = os.path.join(HERE, 'data', 'eisen_bridgetricks.json')
OWN_SETS = os.path.join(ROOT, 'eisen', 'eigen.json')
PROFILES = os.path.join(HERE, 'data', 'profielen.json')
OWN_PROFILES = os.path.join(ROOT, 'eisen', 'eigen_profielen.json')

DEFAULT_N = 1000
MAX_N = int(os.environ.get('RDD_MAX_N', 5000))
MAX_TRIES = 3_000_000
HONOURS = 'AKQJT'
SHORT_FIELDS = set('SHDCshdc')


# ------------------------------------------------------------------ small helpers
def pct(x, d=1):
    return None if x is None else round(100 * float(x), d)


def r2(x, d=2):
    return None if x is None else round(float(x), d)


def binom_se(p, n):
    return float(np.sqrt(max(p * (1 - p), 0.0) / n)) if n else None


def _json(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (set, tuple)): return list(o)
    return str(o)


def _shape(hand):
    return '='.join(str(len(x)) for x in hand.split('.'))


# ------------------------------------------------------------------ constraint library
def _load(path, key):
    try:
        return json.load(open(path, encoding='utf-8')).get(key, [])
    except (OSError, ValueError):
        return []


def constraint_sets():
    return [dict(x, _origin='library') for x in _load(LIBRARY, 'sets')] + [dict(x, _origin='own') for x in _load(OWN_SETS, 'sets')]


def profiles():
    return [dict(x, _origin='library') for x in _load(PROFILES, 'profiles')] + [dict(x, _origin='own') for x in _load(OWN_PROFILES, 'profiles')]


def get_set(set_id):
    for x in constraint_sets():
        if x.get('id') == set_id or x.get('name') == set_id:
            return x
    raise DL.InputError(f"constraint set '{set_id}' not found (list_constraint_sets shows the ids)")


def get_profile(pid):
    for x in profiles():
        if x.get('id') == pid or x.get('name') == pid:
            return x
    raise DL.InputError(f"profile '{pid}' not found (list_profiles shows the ids)")


def merge_constraints(base, extra):
    """Seat specs from `extra` replace those of `base` seat by seat; pair constraints are added."""
    if not base: return extra
    if not extra: return base

    def split(c):
        if 'seats' in c or 'pairs' in c:
            return dict(c.get('seats') or {}), list(c.get('pairs') or [])
        return dict(c), []
    bs, bp = split(base); es, ep = split(extra)
    bs.update(es)
    return dict(seats=bs, pairs=bp + ep)


def _unknown_fields(spec, where):
    """Fields that constraints.normalize would silently drop (a typo costs a whole run otherwise)."""
    bad = []
    if not isinstance(spec, dict):
        return [f'{where}: expected an object, got {type(spec).__name__}']
    for k, v in spec.items():
        if k in CN.FIELDS or k in SHORT_FIELDS or k == '_any':
            if k == 'alts' and v:
                groups = v if isinstance(v[0], list) else [v]
                for gi, g in enumerate(groups):
                    for ai, a in enumerate(g):
                        bad += _unknown_fields(a, f'{where}.alts[{gi}][{ai}]')
            if k == 'len' and isinstance(v, dict):
                bad += [f'{where}.len.{s}: suit must be S, H, D or C' for s in v if s not in 'SHDC']
            continue
        bad.append(f'{where}.{k}: unknown field')
    return bad


def validate_constraints(constraints):
    """Raise InputError on fields the sampler would ignore, on bad seats and on bad pair constraints."""
    if not constraints:
        return
    if not isinstance(constraints, dict):
        raise DL.InputError('constraints must be an object: {"seats": {"N": {...}}, "pairs": [...]}')
    seats = constraints.get('seats') if ('seats' in constraints or 'pairs' in constraints) else constraints
    bad = []
    for k in constraints:
        if k not in ('seats', 'pairs') and ('seats' in constraints or 'pairs' in constraints):
            bad.append(f'{k}: unknown top-level key (use seats and pairs)')
    for s, spec in (seats or {}).items():
        if str(s).upper()[:1] not in DL.SEATS or len(str(s)) > 1:
            bad.append(f'seat {s!r}: must be N, E, S or W'); continue
        bad += _unknown_fields(spec or {}, f'seats.{s}')
    for i, p in enumerate(constraints.get('pairs') or [] if isinstance(constraints, dict) else []):
        if not isinstance(p, dict) or str(p.get('seats', '')).upper() not in ('NS', 'EW', 'SN', 'WE', 'NE', 'NW', 'SE', 'SW', 'EN', 'WN', 'ES', 'WS'):
            bad.append(f'pairs[{i}]: needs "seats" such as "NS" or "EW"'); continue
        for k in p:
            if k not in ('seats', 'hcp', 'suit', 'len'):
                bad.append(f'pairs[{i}].{k}: unknown field (pairs take hcp, or suit with len)')
    if bad:
        raise DL.InputError('constraints not understood: ' + '; '.join(bad) + '. See the guide (constraint syntax).')
    try:
        CN.parse_deal_spec(constraints)
    except Exception as e:
        raise DL.InputError(f'constraints not understood: {e}')


def check_constraints(constraints=None, known_hands=None, constraint_set=None, samples=6, seed=None):
    """Normalised constraints, the share of random deals that satisfy them (with the known hands fixed), what that
    means for a run of 1000 deals, and a few example deals with points and shape per seat."""
    if constraint_set:
        constraints = merge_constraints(get_set(constraint_set).get('constraints'), constraints)
    validate_constraints(constraints)
    known = api._known(known_hands)
    fixed = {s: DL.hand_cards(h) for s, h in known.items()}
    rng = np.random.default_rng(seed)
    probe = 200
    deals, tries = PLAY.sample(fixed, constraints, None, probe, rng, 1_000_000)
    specs, pairs = CN.parse_deal_spec(constraints)
    acc = len(deals) / tries if tries else 0.0
    out = dict(normalised=dict(seats=specs, pairs=pairs), known=sorted(known), accepted=len(deals), tried=int(tries),
               acceptance=acc)
    if not deals:
        out['verdict'] = 'no deal in 1,000,000 random deals satisfies these constraints: they are contradictory or far too narrow'
        return out
    need = 1000 / acc
    out['tries_for_1000'] = int(need)
    out['verdict'] = ('fine' if need < 300_000 else
                      'narrow: 1000 deals need many tries, sampling will be slow' if need < MAX_TRIES else
                      f'too narrow: 1000 deals need about {int(need):,} tries, more than the limit of {MAX_TRIES:,}')
    out['examples'] = [{s: dict(hand=d[s], hcp=DL.hcp(d[s]), shape=_shape(d[s])) for s in DL.SEATS} for d in deals[:samples]]
    # ranges actually seen per constrained seat, so a wrong reading shows at a glance
    seen = {}
    for s in set(specs) | {p['seats'].upper()[i] for p in pairs for i in (0, 1)}:
        h = [DL.hcp(d[s]) for d in deals]; L = np.array([[len(x) for x in d[s].split('.')] for d in deals])
        seen[s] = dict(hcp=[int(min(h)), int(max(h))], **{f'len_{su}': [int(L[:, i].min()), int(L[:, i].max())] for i, su in enumerate(DL.SUITS)})
    out['ranges_seen'] = seen
    return out


# ------------------------------------------------------------------ models in use, for the log
def models_in_use():
    e = api.engine(); out = {}
    for k in ('no_auction', 'cons'):              # without and with constraints or an auction; one file since v10.3
        c = e.cfg.get(k) or {}; p = os.path.join(e.dir, c.get('weights', ''))
        out[k] = dict(weights=c.get('weights'), modified=time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(p))) if os.path.exists(p) else None)
    from . import options
    p = options.model_path()
    out['per_trick'] = dict(weights=os.path.basename(p), model=options.model_name(), modified=time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(p))) if os.path.exists(p) else None)
    return out


# ------------------------------------------------------------------ summaries (what the LLM reads)
LEGEND = ('single_dummy = the model: how often vugraph-level experts make it in practice. '
          'dd_simulation = double dummy averaged over the dealt deals. Percentages are 0-100; *_se is one standard error.')


def _dist(d):
    return {int(k): pct(v) for k, v in (d or {}).items() if v and v >= 0.005}


def sum_deal(r):
    rows = []
    for g in r['lead_table']:
        rows.append(dict(lead=' '.join(g['cards']), p_expert=pct(g.get('p_expert')),
                         dd_tricks_after=r2((g['sd'] or {}).get('tricks'), 0),
                         single_dummy=None if not g.get('re') else dict(set=pct(g['re']['down']), tricks=r2(g['re']['tricks']),
                                                                         imp_vs_best=r2(g['re']['imp']))))
    rows.sort(key=lambda x: -(x['p_expert'] or 0))
    return dict(contract=r['contract'], declarer=r['declarer'], need=r['need'], model=r['model'], dd_tricks=r['dd'],
                single_dummy=dict(p_make=pct(r['p_make']), expected_tricks=r2(r['expected_tricks']), dist=_dist(r['dist']),
                                  p_make_lead_weighted=pct(r.get('p_make_lead_mix'))),
                leads=rows, legend=LEGEND)


def sum_declarer(r):
    if r.get('error'):
        return dict(error=r['error'], n_tried=r.get('n_tried'))
    n = r['n_accepted']
    out = dict(contract=r['contract'], declarer=r['declarer'], lead=r.get('lead'), n=n, n_tried=r['n_tried'], model=r.get('model'),
               dd_simulation=dict(p_make=pct(r['sd_p_make']), p_make_se=pct(binom_se(r['sd_p_make'], n)), tricks=r2(r['sd_tricks']),
                                  dist=_dist(r['sd_dist'])))
    if r.get('p_make') is not None:
        out['single_dummy'] = dict(p_make=pct(r['p_make']), p_make_se=pct(r['p_make_se']), expected_tricks=r2(r['expected_tricks']),
                                   dist=_dist(r['dist']), effective_n=r.get('effective_n'))
    if r.get('leads'):
        out['likely_leads'] = [dict(card=x['card'], p_lead=pct(x['p']), single_dummy_p_make=pct(x['p_make']),
                                    dd_sim_p_make=pct(x['sd_p_make']), effective_n=x['ess']) for x in r['leads'][:8]]
    if r.get('model_missing'):
        out['model_missing'] = r['model_missing']
    out['legend'] = LEGEND
    return out


def _lead_cmp(x):
    return None if not x else dict(set=pct(x['down']), tricks=r2(x['tricks']), imp_vs_best=r2(x['imp']), imp_se=r2(x.get('imp_se')),
                                   mp=pct(x.get('mp')))


def sum_lead(r):
    if r.get('error'):
        return dict(error=r['error'], n_tried=r.get('n_tried'))
    rows = [dict(lead=' '.join(g['cards']), p_expert=pct(g.get('p_expert')), single_dummy=_lead_cmp(g.get('re')),
                 dd_simulation=_lead_cmp(g.get('sd'))) for g in r['lead_table']]
    key = (lambda x: -(x['single_dummy']['imp_vs_best'])) if r.get('re_best') is not None else (lambda x: -(x['dd_simulation']['imp_vs_best']))
    rows.sort(key=key)
    tab = r['lead_table']
    return dict(contract=r['contract'], declarer=r['declarer'], leader=r['leader'], auction=r.get('auction'), n=r['n_accepted'],
                n_tried=r['n_tried'], model=r.get('model'), p_make_before_lead=pct(r.get('p_make')),
                best_single_dummy=' '.join(tab[r['re_best']]['cards']) if r.get('re_best') is not None else None,
                best_dd_simulation=' '.join(tab[r['sd_best']]['cards']) if r.get('sd_best') is not None else None,
                leads=rows, legend=LEGEND + ' set = share of deals the contract goes down; imp_vs_best is for the defence.')


def _opt_cmp(x):
    return None if not x else dict(made=pct(x['made']), tricks=r2(x['tricks']), score=r2(x['score'], 0), imp_vs_best=r2(x['imp']),
                                   imp_se=r2(x.get('imp_se')), mp=pct(x.get('mp')))


def _sum_bid_one(r):
    """One vulnerability and scoring of a compare_bids result: the options, every pair of options compared on the same
    deals, and for an invitation-type option the what-if over the point threshold of the condition."""
    O = r['options']
    labels = [o.get('label') or ' / '.join(f"{c['contract']} {c['declarer']}" for c in o['contracts']) for o in O]
    rows = []
    for i, o in enumerate(O):
        row = dict(option=i, label=labels[i], contracts=o['contracts'], single_dummy=_opt_cmp(o.get('re')), dd_simulation=_opt_cmp(o['sd']))
        if o.get('cond'):
            row['condition_true_share'] = pct(o['share_then'])
        rows.append(row)
    lab = lambda k: labels[k] if k is not None else None
    out = dict(best_single_dummy=lab(r.get('re_best')), best_dd_simulation=lab(r.get('sd_best')), options=rows)
    pairs = []
    for i in range(len(O)):
        for j in range(i + 1, len(O)):
            row = dict(option=labels[i], vs=labels[j])
            for kind, key in (('single_dummy', 're_pairs'), ('dd_simulation', 'sd_pairs')):
                P = r.get(key)
                if P:
                    row[kind] = dict(imp=r2(P['imp'][i][j]), imp_se=r2(P['imp_se'][i][j]), mp=pct(P['mp'][i][j]))
            pairs.append(row)
    if pairs:
        out['pairs'] = pairs
    thr = []
    for i, o in enumerate(O):
        th = o.get('threshold')
        if not th:
            continue
        base = th.get('re') or th.get('sd')
        rows_t = []
        for j, t in enumerate(base['ts']):
            row = dict(hcp_from=int(t), condition_true=pct(base['share'][j]))
            for kind, key in (('single_dummy', 're'), ('dd_simulation', 'sd')):
                x = th.get(key)
                if x:
                    row[kind] = {labels[int(b)]: dict(imp=r2(x['imp'][b][j]), imp_se=r2(x['imp_se'][b][j]), mp=pct(x['mp'][b][j]))
                                 for b in x['imp']}
            rows_t.append(row)
        thr.append(dict(option=labels[i], seat=o.get('cond_seat'), current=base.get('current'), rows=rows_t))
    if thr:
        out['thresholds'] = thr
    return out


def sum_bidding(r):
    if r.get('error'):
        return dict(error=r['error'], n_tried=r.get('n_tried'))
    head = dict(side=r['side'], n=r['n_accepted'], n_tried=r['n_tried'], model=r.get('model'))
    legend = (LEGEND + " Scores and IMPs are from the side's point of view; imp_vs_best is against the best option on the "
              "same deals (paired). pairs: option minus vs, paired, mp = share of deals where option scores better (ties "
              "half). thresholds: what if the condition held from hcp_from points up (to its upper bound); per other option "
              "the IMPs and mp of the conditional option against it, so positive favours the conditional option.")
    if r.get('variants'):
        return dict(head, variants=[dict(vul=v['vul'], scoring=v['scoring'], **_sum_bid_one(v)) for v in r['variants']],
                    legend=legend + ' variants: the same deals under each vulnerability and scoring asked.')
    return dict(head, vul=r.get('vul'), scoring=r['scoring'], **_sum_bid_one(r), legend=legend)


def sum_play_options(r):
    return dict(model=r['model'], mover=r['mover'], viewer=r['viewer'], side=r['side'], contract=r['contract'], need=r['need'],
                layouts=r['layouts'], effective_n=r['ess'],
                cards=[dict(card=c['card'], single_dummy_p_make=pct(c['p_make']), moe95=pct(c['p_make_moe']), expected_tricks=r2(c['e_tricks']),
                            dd_sim_p_make=pct(c['dd_make'])) for c in sorted(r['cards'], key=lambda c: -c['p_make'])],
                warnings=r.get('warnings'), legend='p_make for declarer\'s side, from the view of the player to move. ' + LEGEND)


def sum_play_dd(r):
    out = {k: r.get(k) for k in ('viewer', 'known', 'mover', 'n_accepted', 'n_tried')}
    out['cards'] = r.get('cards')
    return out


# ------------------------------------------------------------------ lead study
def lead_class(hand, card, strain, mode='holding'):
    """Label of a lead for grouping across hands. holding: 'KJx:low', 'xx:top', 'Qx:Q', 'KQJxx:K' (honours AKQJT
    kept, smaller cards as x; a small card is named top, low or by its place from the top, e.g. 4th). coarse:
    '3crd K low'. card: the card itself. In a suit contract a lead in trumps gets the prefix 'trump '."""
    si = DL.SUITS.index(card[0])
    ranks = sorted(hand.split('.')[si], key=DL.RANKS.index)
    if mode == 'card':
        return card
    pos = ranks.index(card[1]); L = len(ranks)
    if card[1] in HONOURS:
        c = card[1]
    elif L == 1:
        c = 'x'
    elif pos == 0:
        c = 'top'
    elif pos == L - 1:
        c = 'low'
    else:
        c = {1: '2nd', 2: '3rd'}.get(pos, f'{pos + 1}th')
    trump = 'trump ' if strain != 'N' and card[0] == strain else ''
    if mode == 'coarse':
        top = next((r for r in ranks if r in 'AKQJ'), 'x')
        kind = 'honour' if card[1] in HONOURS else ('top' if pos == 0 else 'low' if pos == L - 1 else 'mid')
        return f'{trump}{L}crd {top} {kind}'
    pat = ''.join(r if r in HONOURS else 'x' for r in ranks)
    return f'{trump}{pat}:{c}'


def lead_study(contract=None, declarer=None, constraints=None, n=DEFAULT_N, vul='none', scoring='IMPs', seed=None,
               auction=None, dealer=None, leader_hand=None, group='holding', compare=None, constraint_set=None,
               use_set_auction=True, min_deals=20, top=25, max_tries=MAX_TRIES):
    """Opening leads over many deals at once: the leader's hand varies within the constraints (or is fixed with
    leader_hand). Every card the leader holds is scored on every deal, so this costs as much as one lead analysis of
    n deals. Cards are grouped into lead classes (see lead_class); per class: how often it is available, how often
    experts lead it, the share of deals it beats the contract (single dummy and DD), the regret against the best lead
    on the same deal, and how often it is the best lead. `compare`: list of class labels, or of [A, B] pairs: paired
    comparisons on the deals where the leader holds both (difference in set %, and IMPs for the defence)."""
    t0 = time.time()
    st = get_set(constraint_set) if constraint_set else None
    if st:
        constraints = merge_constraints(st.get('constraints'), constraints)
        if use_set_auction and st.get('auction') and not auction:
            auction = ' '.join(st['auction']); dealer = dealer or st.get('dealer')
        declarer = declarer or st.get('declarer')
        vul = vul if vul != 'none' else st.get('vul', 'none')
    validate_constraints(constraints)
    auc = DL.norm_auction(auction) if auction else None
    if auc is not None:
        if not dealer:
            raise DL.InputError('with an auction the dealer is needed')
        dealer = DL.parse_seat(dealer, 'dealer'); ac = DL.auction_contract(auc, dealer)
        if not contract:
            contract = f"{ac[0]}{ac[1]}{'X' * ac[2]}"; declarer = declarer or ac[3]
    if not contract or not declarer:
        raise DL.InputError('give contract and declarer (or an auction with dealer, or a constraint set with an auction)')
    level, strain, dbl = DL.parse_contract(contract); dec = DL.parse_seat(declarer)
    if auc is not None and (ac[0], ac[1], ac[3]) != (level, strain, dec):
        raise DL.InputError(f'the auction ends in {ac[0]}{ac[1]} by {ac[3]}, not {level}{strain} by {dec}')
    leader = DL.LHO[dec]; need = level + 6
    fixed = {}
    if leader_hand:
        h = DL.norm_hand(leader_hand)
        if len(DL.hand_cards(h)) != 13:
            raise DL.InputError('leader_hand needs 13 cards')
        fixed[leader] = DL.hand_cards(h)
    rng = np.random.default_rng(seed)
    deals, tries = PLAY.sample(fixed, constraints, None, int(n), rng, max_tries); t1 = time.time()
    base = dict(contract=f"{level}{strain.replace('N', 'NT')}{'X' * dbl}", declarer=dec, leader=leader, need=need,
                auction=auc, dealer=dealer if auc else None, n_requested=int(n), n_accepted=len(deals), n_tried=int(tries), group=group)
    if not deals:
        return dict(base, error='no deal satisfies the constraints')
    # as api.lead_analysis: the model reads the constraints plus what the calls showed, and the chance after a lead is the
    # average with the card-by-card model (middel.py)
    mc, ign = api._model_cons(None, constraints)
    if auc is not None: mc = api._with_auction(mc, auc, dealer)
    df = make_rows(api._sim_cases(deals, level, strain, dbl, dec, vul, scoring, mc)); t2 = time.time()
    m = api.engine().model(api._pick(auc, None, mc))
    P, Le, Q, held, ddl = m.run(df, after='all'); t3 = time.time()
    if not m.lead_mix:
        raise RuntimeError(f'model {m.name} has no per-lead head; lead_study needs one')
    N = len(deals)
    ddl = np.asarray(ddl).astype(int)
    T = api._tdists(Q, np.clip(ddl, 0, 13))                     # (N, 52, 14) declarer's tricks after each lead
    set_sd = 1 - T[..., need:].sum(-1)                          # single dummy: P(contract goes down) per lead
    set_dd = (ddl < need).astype(float)
    held = np.asarray(held, bool)
    p_make_before = float(api._tdists(P, df['dd'].values.astype(int))[:, need:].sum(1).mean())
    score = api._score_vec(level, strain, dbl, df['decl_vul'].iloc[0] == 'vul')
    from .engine import V3
    D = score[None, :] - score[:, None]; G = np.sign(D) * V3.imps(D)    # [i, j]: defence gains when declarer i under a, j under b

    ALL = [s + r for s in DL.SUITS for r in DL.RANKS]
    best_sd = np.where(held, set_sd, -1).max(1)
    best_dd = np.where(held, set_dd, -1).max(1)
    per_deal = []                                               # {class: [card indices]} per deal
    for i, d in enumerate(deals):
        cls = {}
        for j in np.where(held[i])[0]:
            cls.setdefault(lead_class(d[leader], ALL[j], strain, group), []).append(int(j))
        per_deal.append(cls)

    agg = {}
    for i, cls in enumerate(per_deal):
        for c, js in cls.items():
            a = agg.setdefault(c, dict(n=0, sd=0.0, dd=0.0, exp=0.0, reg_sd=0.0, reg_dd=0.0, best_sd=0, tricks=0.0))
            v_sd = float(set_sd[i, js].mean()); v_dd = float(set_dd[i, js].mean())
            a['n'] += 1; a['sd'] += v_sd; a['dd'] += v_dd; a['exp'] += float(Le[i, js].sum())
            a['reg_sd'] += best_sd[i] - v_sd; a['reg_dd'] += best_dd[i] - v_dd
            a['best_sd'] += int(np.isclose(set_sd[i, js].max(), best_sd[i]))
            a['tricks'] += float((T[i, js] * np.arange(14)).sum(-1).mean())
    classes = []
    for c, a in agg.items():
        k = a['n']
        classes.append(dict(lead_class=c, available=pct(k / N), n=k, expert_leads_it=pct(a['exp'] / k),
                            single_dummy_set=pct(a['sd'] / k), dd_set=pct(a['dd'] / k), declarer_tricks=r2(a['tricks'] / k),
                            regret_single_dummy=pct(a['reg_sd'] / k), regret_dd=pct(a['reg_dd'] / k), is_best_single_dummy=pct(a['best_sd'] / k)))
    classes.sort(key=lambda x: -x['n'])
    shown = [x for x in classes if x['n'] >= min_deals]
    shown.sort(key=lambda x: x['regret_single_dummy'])
    # what experts lead overall, by class
    expert = {}
    for i, cls in enumerate(per_deal):
        for c, js in cls.items():
            expert[c] = expert.get(c, 0.0) + float(Le[i, js].sum())
    expert_top = sorted(({'lead_class': c, 'share': pct(v / N)} for c, v in expert.items()), key=lambda x: -x['share'])[:10]

    # paired comparisons
    pairs_out, pair_examples = [], {}
    if compare:
        if all(isinstance(x, str) for x in compare):
            prs = [(compare[a], compare[b]) for a in range(len(compare)) for b in range(a + 1, len(compare))]
        else:
            prs = [tuple(x) for x in compare]
        known_cls = set(agg)
        for A, B in prs:
            for X in (A, B):
                if X not in known_cls:
                    near = [c for c in known_cls if X.split(':')[0] in c][:5]
                    raise DL.InputError(f"lead class '{X}' never occurs with group='{group}'" + (f'; similar: {near}' if near else ''))
            idx = [i for i, cls in enumerate(per_deal) if A in cls and B in cls]
            k = len(idx)
            if k == 0:
                pairs_out.append(dict(a=A, b=B, n=0, note='never available together')); continue
            dsd = np.array([set_sd[i, per_deal[i][A]].mean() - set_sd[i, per_deal[i][B]].mean() for i in idx])
            ddd = np.array([set_dd[i, per_deal[i][A]].mean() - set_dd[i, per_deal[i][B]].mean() for i in idx])
            imps = np.array([T[i, per_deal[i][A]].mean(0) @ G @ T[i, per_deal[i][B]].mean(0) for i in idx])
            se = lambda v: float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
            pairs_out.append(dict(a=A, b=B, n=k, set_diff_single_dummy=pct(dsd.mean()), set_diff_single_dummy_se=pct(se(dsd)),
                                  set_diff_dd=pct(ddd.mean()), set_diff_dd_se=pct(se(ddd)),
                                  imps_for_defence_a_vs_b=r2(imps.mean()), imps_se=r2(se(imps)),
                                  a_better_single_dummy=pct((dsd > 1e-9).mean()), b_better_single_dummy=pct((dsd < -1e-9).mean())))
            order = np.argsort(-np.abs(dsd))[:10]
            pair_examples[f'{A} vs {B}'] = [dict(deal=deals[idx[o]], set_a=pct(set_sd[idx[o], per_deal[idx[o]][A]].mean()),
                                                 set_b=pct(set_sd[idx[o], per_deal[idx[o]][B]].mean()), dd_after_lead={ALL[j]: int(ddl[idx[o], j]) for j in per_deal[idx[o]][A] + per_deal[idx[o]][B]})
                                            for o in order]
    records = [dict(deal=d, classes={c: dict(cards=[ALL[j] for j in js], set_sd=round(float(set_sd[i, js].mean()), 3),
                                              dd_after=[int(ddl[i, j]) for j in js], p_expert=round(float(Le[i, js].sum()), 3))
                                     for c, js in per_deal[i].items()}) for i, d in enumerate(deals)]
    return dict(base, model=m.name, model_after_lead=api._after_name(m), **api._cons_out(m, mc, ign), p_make_before_lead=p_make_before, classes=classes, shown=shown[:top], expert_top=expert_top,
                pairs=pairs_out, pair_examples=pair_examples, deals=records,
                seconds=round(time.time() - t0, 1), seconds_sampling=round(t1 - t0, 1), seconds_dd=round(t2 - t1, 1), seconds_model=round(t3 - t2, 1))


def sum_lead_study(r):
    if r.get('error'):
        return dict(error=r['error'], n_tried=r.get('n_tried'))
    keys = ('contract', 'declarer', 'leader', 'auction', 'dealer', 'group', 'n_accepted', 'n_tried', 'model', 'model_after_lead')
    return dict({k: r.get(k) for k in keys}, p_make_before_lead=pct(r['p_make_before_lead']),
                lead_classes=r['shown'], n_classes_total=len(r['classes']), what_experts_lead=r['expert_top'], pairs=r['pairs'],
                legend=('Per lead class over the deals where the leader holds it: available = share of deals; expert_leads_it = '
                        'how often the model\'s lead head picks a card of that class when available; *_set = share of deals it '
                        'beats the contract; regret = set % lost against the best lead on the same deal (0 is best); pairs are '
                        'paired on deals where the leader holds both. Classes on different deals come from different hands, so '
                        'compare classes with pairs, not by their set %. single_dummy after a lead is the mean of two models, '
                        'see model_after_lead.'))


# ------------------------------------------------------------------ tool registry: run, log, summarise
def _tool_analyse_deal(deal, contract, declarer, vul='none', scoring='IMPs', auction=None, dealer=None, constraints=None,
                       constraint_set=None):
    if constraint_set: constraints = merge_constraints(get_set(constraint_set).get('constraints'), constraints)
    if constraints: validate_constraints(constraints)
    return api.per_lead(deal, contract, declarer, vul, scoring, auction, dealer, constraints=constraints)


def _tool_declarer(known_hands, contract, declarer, constraints=None, lead=None, n=DEFAULT_N, vul='none', scoring='IMPs',
                   seed=None, constraint_set=None):
    if constraint_set: constraints = merge_constraints(get_set(constraint_set).get('constraints'), constraints)
    validate_constraints(constraints)
    return api.declarer_play(known_hands, contract, declarer, constraints, lead, n, vul, scoring, seed, MAX_TRIES)


def _tool_lead(leader_hand, contract=None, declarer=None, constraints=None, n=DEFAULT_N, vul='none', scoring='IMPs', seed=None,
               auction=None, dealer=None, constraint_set=None, use_set_auction=True):
    if constraint_set:
        st = get_set(constraint_set); constraints = merge_constraints(st.get('constraints'), constraints)
        if use_set_auction and st.get('auction') and not auction:
            auction, dealer = ' '.join(st['auction']), dealer or st.get('dealer')
        declarer = declarer or st.get('declarer')
    if auction and not contract:
        if not dealer: raise DL.InputError('with an auction the dealer is needed')
        ac = DL.auction_contract(DL.norm_auction(auction), DL.parse_seat(dealer, 'dealer'))
        contract, declarer = f"{ac[0]}{ac[1]}{'X' * ac[2]}", declarer or ac[3]
    validate_constraints(constraints)
    return api.lead_analysis(leader_hand, contract, declarer, constraints, n, vul, scoring, seed, MAX_TRIES, None, auction, dealer)


def _tool_bidding(known_hands, options, constraints=None, n=DEFAULT_N, vul='none', scoring='IMPs', side=None, seed=None,
                  dealer=None, constraint_set=None):
    if constraint_set: constraints = merge_constraints(get_set(constraint_set).get('constraints'), constraints)
    validate_constraints(constraints)
    return api.bidding(known_hands, options, constraints, n, vul, scoring, side, seed, True, False, MAX_TRIES, dealer)


def _tool_play_options(known_hands, contract, declarer, played, constraints=None, n=500, seed=None, vul='none', scoring='IMPs',
                       auction=None, dealer=None):
    from . import options
    validate_constraints(constraints)
    return options.play_options(known_hands, contract, declarer, played, constraints, n, seed or 0, vul, scoring, auction, dealer)


def _tool_play_dd(deal, contract, declarer, played=(), constraints=None, n=500, seed=None):
    validate_constraints(constraints)
    return api.play_position_sd(deal, contract, declarer, played, constraints, n, seed)


def _tool_check(**kw):
    return check_constraints(**kw)


TOOLS = {
    'analyse_deal': (_tool_analyse_deal, sum_deal),
    'declarer_simulation': (_tool_declarer, sum_declarer),
    'opening_lead': (_tool_lead, sum_lead),
    'compare_bids': (_tool_bidding, sum_bidding),
    'play_options': (_tool_play_options, sum_play_options),
    'play_dd_simulation': (_tool_play_dd, sum_play_dd),
    'lead_study': (lead_study, sum_lead_study),
}

_log_lock = threading.Lock()


def _record(tool, args, full, summary, seconds):
    os.makedirs(RUNS, exist_ok=True)
    rid = time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:4]
    models = models_in_use()
    with open(os.path.join(RUNS, rid + '.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(id=rid, tool=tool, args=args, models=models, seconds=seconds, summary=summary, result=full), f, default=_json)
    head = {k: summary.get(k) for k in ('contract', 'declarer', 'auction', 'n', 'n_accepted', 'best_single_dummy', 'error') if summary.get(k) is not None}
    if summary.get('variants'):
        head['best_single_dummy'] = {f"{v['vul']}/{v['scoring']}": v.get('best_single_dummy') for v in summary['variants']}
    with _log_lock, open(os.path.join(RUNS, 'runs.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(id=rid, time=time.strftime('%Y-%m-%d %H:%M:%S'), tool=tool, args=args, headline=head,
                                models={k: v['weights'] for k, v in models.items()}, seconds=seconds), default=_json) + '\n')
    return rid


def run(tool, **args):
    """Run one tool with logging. Fills a random seed when the tool takes one and none was given, and caps n."""
    fn, summ = TOOLS[tool]
    args = {k: v for k, v in args.items() if v is not None}
    import inspect
    params = inspect.signature(fn).parameters
    unknown = [k for k in args if k not in params]
    if unknown:
        raise DL.InputError(f'{tool}: unknown argument(s) {unknown}')
    if 'seed' in params and args.get('seed') is None:
        args['seed'] = random.randint(1, 10 ** 6)
    note = None
    if 'n' in args and int(args['n']) > MAX_N:
        note = f"n capped at {MAX_N} (asked {args['n']})"; args['n'] = MAX_N
    t0 = time.time()
    full = fn(**args)
    secs = round(time.time() - t0, 1)
    summary = summ(full)
    summary['seconds'] = secs
    if args.get('seed') is not None: summary['seed'] = args['seed']
    if note: summary['note'] = note
    got, asked = full.get('n_accepted'), full.get('n_requested')
    if got and asked and got < asked:
        summary['warning'] = (f'only {got} of {asked} deals satisfied the constraints within {MAX_TRIES:,} tries: the numbers rest '
                              f'on fewer deals, and the constraints may be narrower than intended (check_constraints)')
    summary['run_id'] = _record(tool, args, full, summary, secs)
    return summary


# ------------------------------------------------------------------ runs
def list_runs(limit=20, tool=None):
    p = os.path.join(RUNS, 'runs.jsonl')
    try:
        lines = open(p, encoding='utf-8').read().splitlines()
    except OSError:
        return []
    rows = [json.loads(x) for x in lines if x.strip()]
    if tool: rows = [x for x in rows if x['tool'] == tool]
    return rows[-int(limit):][::-1]


def load_run(run_id):
    p = os.path.join(RUNS, os.path.basename(run_id) + '.json')
    if not os.path.exists(p):
        raise DL.InputError(f"run '{run_id}' not found")
    return json.load(open(p, encoding='utf-8'))


def run_deals(run_id, which='all', limit=10, lead_class_=None):
    """Example deals from a run: which = down / made / all (declarer_simulation, opening_lead), or for a lead_study
    the deals where lead_class_ is available, worst first for the defence."""
    R = load_run(run_id); res = R['result']; tool = R['tool']
    need = res.get('need')
    if tool == 'lead_study':
        rows = res.get('deals') or []
        if lead_class_:
            rows = [x for x in rows if lead_class_ in x['classes']]
            rows.sort(key=lambda x: x['classes'][lead_class_]['set_sd'])
        return dict(run_id=run_id, tool=tool, n=len(rows), deals=rows[:int(limit)])
    rows = res.get('deals') or []
    if which == 'down':
        rows = [x for x in rows if (x['p'] if x.get('p') is not None else (x['dd'] >= need)) < 0.5]
    elif which == 'made':
        rows = [x for x in rows if (x['p'] if x.get('p') is not None else (x['dd'] >= need)) >= 0.5]
    elif which == 'dd_down':
        rows = [x for x in rows if x['dd'] < need]
    return dict(run_id=run_id, tool=tool, need=need, n=len(rows), deals=rows[:int(limit)],
                note='p = single dummy P(make) on that deal; dd = declarer\'s double dummy tricks')


# ------------------------------------------------------------------ background jobs
class Jobs:
    """One worker: analyses run one after another (they use every core the laptop has, and the models are shared)."""

    def __init__(self):
        self.ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rdd-job')
        self.jobs = {}; self.lock = threading.Lock(); self.order = []

    def submit(self, tool, args):
        jid = 'job-' + uuid.uuid4().hex[:8]
        job = dict(id=jid, tool=tool, args=args, status='queued', created=time.time(), started=None, finished=None, result=None, error=None)

        def work():
            job['status'] = 'running'; job['started'] = time.time()
            try:
                api.take_note(); job['result'] = r = run(tool, **args); job['status'] = 'done'
                note = api.take_note()                  # e.g. the auction could not be translated: not a silent loss
                if note and isinstance(r, dict): r['warnings'] = [*(r.get('warnings') or []), note]
            except DL.InputError as e:
                job['error'] = str(e); job['status'] = 'error'
            except FileNotFoundError as e:
                job['error'] = f'model files missing: {e}'; job['status'] = 'error'
            except Exception as e:
                traceback.print_exc()
                job['error'] = f'{type(e).__name__}: {e}'; job['status'] = 'error'
            job['finished'] = time.time()
            return job
        with self.lock:
            self.jobs[jid] = job; self.order.append(jid)
        job['future'] = self.ex.submit(work)
        return job

    def view(self, job, with_result=True):
        out = {k: job[k] for k in ('id', 'tool', 'status')}
        now = time.time()
        if job['status'] == 'queued':
            out['queued_ahead'] = sum(1 for j in self.order if self.jobs[j]['status'] in ('queued', 'running') and self.jobs[j]['created'] < job['created'])
        if job['started']: out['running_seconds' if job['status'] == 'running' else 'seconds'] = round((job['finished'] or now) - job['started'], 1)
        if job['status'] == 'error': out['error'] = job['error']
        if job['status'] == 'done' and with_result: out['result'] = job['result']
        return out

    def get(self, jid):
        if jid not in self.jobs:
            raise DL.InputError(f"job '{jid}' not found (jobs live only as long as the server process)")
        return self.jobs[jid]

    def list(self):
        return [self.view(self.jobs[j], with_result=False) for j in self.order[-30:]][::-1]


JOBS = Jobs()


# ------------------------------------------------------------------ saving a run as an analysis in the app
SCENARIO_FILES = [os.path.join(ROOT, 'eisen', 'scenarios.json')]          # the app run from this folder
_appdata = os.environ.get('APPDATA')
if _appdata and os.path.isdir(os.path.join(_appdata, 'Single Dummy Solver')):  # the installed app keeps its own list
    SCENARIO_FILES.append(os.path.join(_appdata, 'Single Dummy Solver', 'eisen', 'scenarios.json'))


def _range_txt(r, top):
    if not r: return ''
    lo, hi = int(r[0]), int(r[1])
    return '' if (lo, hi) == (0, top) else f'{lo}+' if hi >= top else f'-{hi}' if lo <= 0 else f'{lo}-{hi}' if lo != hi else str(lo)


def _ui_branch(br, dealer):
    """One contract of an option as the app's 'Welk bod?' panel keeps it."""
    level, strain, dbl = DL.parse_contract(br['contract'])
    k = dict(level=level, strain=strain, dbl=dbl, decl=DL.parse_seat(br['declarer']), aucErr=None)
    if br.get('auction'):
        k['aucTxt'] = DL.norm_auction(br['auction'])
    cons = (br.get('constraints') or {}).get('seats') or {}
    if cons:
        k['cons'] = {s: dict(hcp=_range_txt(c.get('hcp'), 37), **{su: _range_txt((c.get('len') or {}).get(su), 13) for su in 'SHDC'})
                     for s, c in cons.items()}
    return k


def _ui_state(args, vul, scoring):
    """The app's state for a compare_bids run: the known hands, the deal constraints and the options."""
    known = api._known(args['known_hands'])
    owner = {}
    for seat, h in known.items():
        for c in DL.hand_cards(h):
            owner[c] = seat
    me = next(iter(known)); dealer = DL.parse_seat(args.get('dealer') or 'N')
    cons = merge_constraints(get_set(args['constraint_set']).get('constraints'), args.get('constraints')) if args.get('constraint_set') else (args.get('constraints') or {})
    opts, notes = [], []
    for o in args['options']:
        if o.get('cond'):
            sp = o['cond'].get('spec') or {}
            h = sp.get('hcp') or [None, None]; ln = sp.get('len') or {}
            su, sl = (next(iter(ln.items())) if len(ln) == 1 else ('', None))
            if set(sp) - {'hcp', 'len'} or len(ln) > 1:
                notes.append(f"option '{o.get('label')}': the app's panel keeps only points and one suit length of the condition; the saved result has the full condition")
            opts.append(dict(type='i', label=o.get('label') or '', cond=dict(seat=DL.parse_seat(o['cond']['seat']), hmin=h[0], hmax=h[1], suit=su or '',
                             slen=(sl[0] if sl else None)), then=_ui_branch(o['then'], dealer), **{'else': _ui_branch(o['else'], dealer)}))
        else:
            opts.append(dict(type='c', label=o.get('label') or '', k=_ui_branch(o, dealer)))
    st = dict(mode='bid', owner=owner, active=me, cmode='contract', level=3, strain='N', dbl=0, decl=me, dealer=dealer, vul=vul,
              scoring=scoring, calls=[], cons=dict(cons.get('seats') or {}), pairs=list(cons.get('pairs') or []), lead=None, me=me,
              bidPartner=len(known) > 1, opts=opts, playKnown='decl', played=[], orig=None)
    return st, notes


def _ui_summary(r):
    O = r['options']
    return dict(side=r['side'], n=r['n_accepted'],
                options=[dict(label=o['label'], sd={k: o['sd'].get(k) for k in ('made', 'imp', 'mp')},
                              re={k: o['re'].get(k) for k in ('made', 'imp', 'mp')} if o.get('re') else None) for o in O],
                best_sd=O[r['sd_best']]['label'] if r.get('sd_best') is not None else None,
                best_re=O[r['re_best']]['label'] if r.get('realistic') and r.get('re_best') is not None else None)


def save_scenario(run_id, name, variant=None):
    """Save a compare_bids run as an analysis in the app (Bewaarde spellen, question 'Welk bod?'), with the hands,
    constraints, options and the result, so it opens there as if it was computed in the app. A run with several
    vulnerabilities or scorings becomes one analysis per variant (name plus ', vul/scoring'), or only `variant`
    ('both/IMPs'). An analysis with the same name is replaced, as in the app."""
    x = load_run(run_id)
    if x['tool'] != 'compare_bids':
        raise DL.InputError('save_scenario saves compare_bids runs (the "Welk bod?" question)')
    args, res = x['args'], x['result']
    if res.get('error'):
        raise DL.InputError('this run has no result to save')
    labels = [o.get('label') or ' / '.join(f"{c['contract']} {c['declarer']}" for c in o['contracts']) for o in res['options']]
    parts = res.get('variants') or [dict(vul=res.get('vul') or args.get('vul', 'none'), scoring=res.get('scoring') or args.get('scoring', 'IMPs'))]
    if variant:
        parts = [v for v in parts if f"{v['vul']}/{v['scoring']}".lower() == variant.lower()]
        if not parts:
            raise DL.InputError(f"no variant '{variant}' in this run")
    many = len(parts) > 1
    sc_all = {}
    for f in SCENARIO_FILES:
        try:
            sc_all[f] = json.load(open(f, encoding='utf-8')).get('scenarios', [])
        except (OSError, ValueError):
            sc_all[f] = []
    saved, notes = [], []
    for v in parts:
        r = {k: val for k, val in res.items() if k != 'variants'}
        if res.get('variants'):
            r.update({k: v[k] for k in ('options', 'sd_best', 're_best', 'sd_pairs', 're_pairs', 'realistic')})
        r['options'] = [dict(o, label=labels[i]) for i, o in enumerate(r['options'])]
        r['vul'], r['scoring'] = v['vul'], v['scoring']
        r['note'] = f'Gerekend via de MCP-koppeling, run {run_id}'
        st, nt = _ui_state(args, v['vul'], v['scoring']); notes += nt
        nm = f"{name}, {v['vul']}/{v['scoring']}" if many else name
        sid = 'sc-' + str(int(time.time() * 1000)) + str(len(saved))
        entry = dict(id=sid, name=nm, mode='bid', saved=time.strftime('%Y-%m-%d %H:%M'), state=st, result=r, summary=_ui_summary(r))
        for f, sc in sc_all.items():
            sc_all[f] = [y for y in sc if not (y.get('name') == nm and y.get('mode') == 'bid')] + [entry]
        saved.append(dict(id=sid, name=nm))
    for f, sc in sc_all.items():
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tmp = f + '.tmp'
        json.dump({'scenarios': sc}, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
        os.replace(tmp, f)
    return dict(saved=saved, files=list(sc_all), notes=sorted(set(notes)) or None,
                hint='In the app: Bewaarde spellen; reopen the list if the app was already open')
