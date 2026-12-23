"""Realistic option table during the play: per legal card of the player to move, the chance of making, the expected
number of tricks and the DD-gemiddelde, with the per-card model: Vkaart (Kaggle "rdd vkaart", see vkaart.py) when
weights/vkaart.json and its weights are there, else v14 (model_B_all.pt).

All numbers come from rdd_play.evaluate (rdd/_vendor/rdd_play.py, byte-identical to the Kaggle version), run through
fastplay.evaluate: the same steps and numbers, with double dummy in batches on all cores (3-4x faster; RDD_SLOW_EVAL=1
runs the original). This module only builds its spec from the app's state, loads the model once, and adds margins of
error and warnings. Two things sit around evaluate without changing it:
  * endplay: where it cannot be imported (Python 3.14 on Windows), rdd/_shim/endplay stands in, with double dummy
    through rdd/dds.py (the same DDS 2.9 solver, equal cards expanded as endplay 0.5 does).
  * layouts: dealt by play.sample (vectorised, every eis at once: points, lengths, shapes, good suits, pairs, ...),
    uniform over the layouts consistent with the play, as rdd_play's own sampling with a filter was. Keyed: after a
    hidden card about half of the deals are the same as before it, and their double dummy and features are kept.

v8 (engine.py) stays in use before the opening lead; v14 starts from the first card played.
"""
import importlib, os, sys, threading, time
import numpy as np

from . import deal as DL
from . import play as PLAY
from . import constraints as CON

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, '_vendor')
SHIM = os.path.join(HERE, '_shim')
MODEL_FILE = 'model_B_all.pt'
MODEL_NAME = 'v14 (model_B_all, per slag)'
CURRENT = 'model_vkaart_v4.pt'   # the current card-by-card model; any other gets a warning
LOW_ESS = 20                 # warn below this many effective layouts
LOW_FIT = 0.10               # warn when the effective share of the layouts is below this

_R = None; _net = None; _lab = None; _loaded = None; _load_lock = threading.Lock(); _run_lock = threading.Lock(); _load_error = None


def _rdd_play():
    """Import the vendored rdd_play, with the endplay stand-in only when the real endplay is missing."""
    global _R
    if _R is None:
        if VENDOR not in sys.path:
            sys.path.insert(0, VENDOR)
        try:
            from . import dds as _DDS
            if os.environ.get('RDD_FORCE_SHIM') or _DDS.backend() == 'macroxue':
                raise ImportError('stand-in: double dummy through rdd/dds.py')
            importlib.import_module('endplay.dds')
        except ImportError:
            for k in [k for k in sys.modules if k == 'endplay' or k.startswith('endplay.')]:
                del sys.modules[k]
            sys.path.insert(0, SHIM)
        _R = importlib.import_module('rdd_play')
    return _R


def _vk():
    from .engine import WEIGHTS
    from . import vkaart as VK
    return VK.config(WEIGHTS)


def _cfg_key(c):
    return (c['weights'], c['heads'], c['layers']) if c else MODEL_FILE


def model_name():
    """Name of the model the app uses: the loaded one, unless vkaart.json changed since (then the next load switches)."""
    c = _vk()
    if _loaded is not None and _loaded[0] == _cfg_key(c):
        c = _loaded[1]
    return c['name'] if c else MODEL_NAME


def model_path():
    from .engine import WEIGHTS
    c = _vk()
    return os.path.join(WEIGHTS, c['weights'] if c else MODEL_FILE)


def available():
    return os.path.exists(model_path())


def load():
    """The network and the suit-combination labels, loaded once (at start-up by the server, else on first use)."""
    global _net, _lab, _load_error, _loaded
    with _load_lock:
        c = _vk()
        if _net is not None and _loaded is not None and _loaded[0] != _cfg_key(c):
            _net = None; _load_error = None        # vkaart.json changed while the server ran: load the new model
        if _net is None:
            if not available():
                raise FileNotFoundError(f'model per kaart not found: {model_path()}')
            R = _rdd_play()
            from .api import engine
            _lab = engine().lab                     # dd_suite.load_labels on the same CSV as rdd_play.load_labels
            if _lab is None:
                raise FileNotFoundError('suit_combination_labels_8.csv is missing in rdd/data; v14 needs it')
            _net = R.load_model(model_path(), heads=c['heads'], layers=c['layers']) if c else R.load_model(model_path())
            if c and c.get('vk4'):
                from . import vk4
                _net = vk4.Net4(_net)
            _loaded = (_cfg_key(c), c)
    return _net, _lab


def preload():
    """For the server's start-up thread: load now, remember a failure instead of raising."""
    global _load_error
    try:
        if available():
            load()
    except Exception as e:                         # shown when the user asks for the table
        _load_error = f'{type(e).__name__}: {e}'
    try:                                           # the v9 feature tables (v10, Vkaart): else the first analysis waits for them
        import importlib
        importlib.import_module('rdd.engine').v9_tables()
    except Exception:
        pass                                       # the analysis that needs them reports what is missing


def evaluate_spec(spec, n=200, weight=1, seed=0, extra=None, sampler=None):
    """rdd_play.evaluate on a spec in its own format, with the loaded model (through fastplay.evaluate: the same
    numbers, double dummy in batches). extra: optional filter on full layouts ({seat: list of 13 cards}) for eisen
    rdd_play cannot express, applied to rdd_play's own sampling. sampler: optional f(n, rng) -> layouts in place of
    rdd_play's sampling (play_options passes play.sample with every eisen). Returns (table, info) as evaluate does;
    info also holds 'candidates' when a filter or sampler was used."""
    R = _rdd_play(); net, lab = load()
    with _run_lock:
        if _loaded[1] is not None:       # Vkaart: the v10 deal features on top of rdd_play's own
            from . import vkaart as VK
            ext = None
            if spec.get('auction'):              # as in training: the boxes the bid translator gives for the auction
                from .api import _auction_cons
                ext = _auction_cons(spec['auction'], spec.get('dealer'))
            orig_sf = R.static_features; R.static_features = VK.static_features(orig_sf, spec.get('constraints'), ext)
            try:
                return _evaluate_spec(R, net, lab, spec, n, weight, seed, extra, sampler, _board_key(spec, ext))
            finally:
                R.static_features = orig_sf
        return _evaluate_spec(R, net, lab, spec, n, weight, seed, extra, sampler, _board_key(spec, None))


def _board_key(spec, ext):
    """All that the features of a deal depend on, apart from the deal: the spec without the cards played, what the auction
    showed, the level of play and the model (fastplay.deal_features)."""
    import json
    from . import level as LV
    return json.dumps([_loaded[0], {k: v for k, v in spec.items() if k != 'played'}, ext, LV.field_input()], sort_keys=True, default=str)


def _filtered_sampler(R, spec, extra, seen):
    """rdd_play's sampling with an extra filter on the full layouts (seen[0] counts the candidates)."""
    def sampler(n_, rng):
        out = []
        for _ in range(60):
            got = R.sample_layouts(spec, max(50, n_ - len(out)), rng, max_tries=50000)
            if not got:
                break
            seen[0] += len(got)
            out += [h for h in got if extra(h)]
            if len(out) >= n_:
                break
        return out[:n_]
    return sampler


def _evaluate_spec(R, net, lab, spec, n, weight, seed, extra, sampler=None, keep=None):
    from . import fastplay as FP
    seen = [0]
    if sampler is None and extra is not None:
        sampler = _filtered_sampler(R, spec, extra, seen)
    elif sampler is not None:
        inner = sampler

        def sampler(n_, rng):
            lay = inner(n_, rng); seen[0] += getattr(inner, 'tried', len(lay)); return lay
    if os.environ.get('RDD_SLOW_EVAL'):          # the original, one DDS call per position (for comparison)
        orig = R.sample_layouts
        if sampler is not None:
            R.sample_layouts = lambda sp, n_, rng, max_tries=200000: sampler(n_, rng)
        try:
            R_, info = R.evaluate(spec, net, lab, n=n, weight=weight, seed=seed)
        finally:
            R.sample_layouts = orig
    else:
        R_, info = FP.evaluate(R, spec, net, lab, n=n, weight=weight, seed=seed, sampler=sampler, keep=keep)
    if sampler is not None:
        info['candidates'] = seen[0]
    return R_, info


def deal_sampler(fixed, constraints, voids, max_tries=2_000_000):
    """play.sample as a sampler for evaluate_spec: the hidden cards dealt in batches, every eisen (points, lengths,
    shapes, alts, pairs, ...) checked on the whole batch at once. Uniform over the layouts consistent with the play and
    the eisen, as rdd_play's own sampling with a filter, but vectorised. f.tried: candidate deals looked at."""
    def f(n_, rng):
        deals, tries = PLAY.sample(fixed, constraints, voids, n_, rng, max_tries, keyed=True)
        f.tried = int(tries)
        return [{s: DL.hand_cards(d[s]) for s in DL.SEATS} for d in deals]
    f.tried = 0
    return f


# ------------------------------------------------------------------ from the app's state to a spec
SIMPLE = {'hcp', 'len', 'note', 'label', 'freq'}


def _split_constraints(constraints, hidden):
    """App eisen -> (rdd_play constraints for the hidden hands, extra filter or None)."""
    specs, pairs = CON.parse_deal_spec(constraints)
    simple, rich = {}, {}
    for s in hidden:
        sp = specs.get(s)
        if not sp:
            continue
        c = {}
        if sp.get('hcp'): c['hcp'] = list(sp['hcp'])
        for su, v in (sp.get('len') or {}).items(): c[su] = list(v)
        if c: simple[s] = c
        if set(sp) - SIMPLE: rich[s] = sp
    pairs = [p for p in pairs if p.get('hcp') or p.get('suit')]
    if not rich and not pairs:
        return simple, None

    def extra(h):
        feats = {}
        for s in DL.SEATS:
            H = np.zeros((1, 52), bool); H[0, [CON.card_ix(c) for c in h[s]]] = True; feats[s] = CON.Feats(H)
        for s, sp in rich.items():
            if not CON.clause(feats[s], sp)[0]:
                return False
        return all(CON.pair_mask(feats, p)[0] for p in pairs)
    return simple, extra


def equivalent_groups(cards, played):
    """The cards of the player to move in groups of equivalent cards: one suit, and every rank between two of them
    already played (T9, or T8 once the 9 is gone). Such cards win the same tricks in every layout, so they get one
    row with one value (the mean over the group: the model can differ a little between them, double dummy cannot).
    Highest card first in each group; groups in suit and rank order."""
    gone = set(played); out = []
    for su in DL.SUITS:
        cs = sorted((c for c in cards if c[0] == su), key=lambda c: DL.RANKS.index(c[1]))
        for c in cs:
            g = out[-1] if out and out[-1][0][0] == su else None
            if g is not None:
                a, b = DL.RANKS.index(g[-1][1]), DL.RANKS.index(c[1])
                if all(su + DL.RANKS[k] in gone for k in range(a + 1, b)):
                    g.append(c); continue
            out.append([c])
    return out


def _moe(p, ess):
    """95% margin of error of a share estimated from `ess` effective layouts (binomial; for the realistic chance,
    which averages probabilities rather than 0/1 outcomes, this is an upper bound)."""
    return float(1.96 * np.sqrt(max(p * (1 - p), 0.0) / max(ess, 1.0)))


def play_options(known_hands, contract, declarer, played, constraints=None, n=200, seed=0, vul='none',
                 scoring='IMPs', auction=None, dealer=None):
    """Option table for the player to move, from the view of the player who decides (own hand and dummy).

    known_hands  {seat: 'S.H.D.C'}; hands the decider cannot see are left out even when given
    played       cards played so far, at least the opening lead (before it the app uses v8)
    constraints  app eisen ({'seats': {...}, 'pairs': [...]}) for the hidden hands
    Per card (declarer's view): p_make, e_tricks, dd_make, each share with its 95% margin."""
    t0 = time.time()
    hands = {DL.parse_seat(k, 'hand'): DL.norm_hand(v) for k, v in (known_hands or {}).items() if v}
    DL.check_hands(hands, full=len(hands) == 4)
    level, strain, dbl = DL.parse_contract(contract); dec = DL.parse_seat(declarer)
    played = [DL.norm_card(c) for c in (played or [])]
    if not played:
        raise DL.InputError('het model per kaart begint bij de eerste gespeelde kaart; voor de uitkomst gebruikt de app v10')
    st = PLAY.replay(hands, dec, strain, played)
    if st['done']:
        raise DL.InputError('het spel is uit')
    viewer, sees = PLAY.viewer_of(st, dec, played)
    if not all(s in hands for s in sees):
        raise DL.InputError(f'de hand van wie beslist ({viewer}) en de dummy moeten bekend zijn')
    hidden = [s for s in DL.SEATS if s not in sees]
    simple, extra = _split_constraints(constraints, hidden)
    sampler = None
    specs, pairs = CON.parse_deal_spec(constraints)
    cons = {'seats': {s: v for s, v in specs.items() if s in hidden}, 'pairs': pairs}
    if len(hidden) == 2:             # dealt by play.sample: vectorised, every eis at once, and deals carry over to the next card
        fixed = {s: (DL.hand_cards(hands[s]) if s in sees else list(st['played_by'][s])) for s in DL.SEATS}
        sampler = deal_sampler(fixed, cons if cons['seats'] or pairs else None, {s: st['voids'][s] for s in hidden})
    spec = dict(hands={s: (hands[s] if s in sees else '') for s in DL.SEATS}, declarer=dec,
                contract=f'{level}{strain}', dbl=dbl, vul=vul or 'none', scoring=scoring or 'IMPs',
                dealer=(dealer or 'N') if auction else 'N', auction=DL.norm_auction(auction) if auction else None, played=played, constraints=simple)
    try:
        R_, info = evaluate_spec(spec, n=int(n), seed=int(seed), extra=None if sampler else extra, sampler=sampler)
    except ValueError as e:
        raise DL.InputError(f'geen verdeling past bij de eisen en het spel tot nu toe ({e})')
    if info['mover'] != st['mover']:
        raise RuntimeError(f"rdd_play has {info['mover']} to move, the app {st['mover']}")
    ess, lay = info['ess'], info['layouts']
    rows = {r['card']: r for r in R_.to_dict('records')}
    cards = []
    for g in equivalent_groups(list(rows), played):
        m = [rows[c] for c in g]; avg = lambda k: float(np.mean([x[k] for x in m]))
        pmk, ddm = avg('p_make'), avg('dd_make')
        cards.append(dict(card=g[0], cards=g, p_make=pmk, p_make_moe=_moe(pmk, ess), e_tricks=avg('e_tricks'),
                          dd_make=ddm, dd_make_moe=_moe(ddm, ess), layouts=int(min(x['layouts'] for x in m)),
                          each={c: round(float(rows[c]['p_make']), 4) for c in g} if len(g) > 1 else None))
    cards.sort(key=lambda x: -x['p_make'])
    warnings = []
    if lay < int(n):
        warnings.append(f'Maar {lay} van de {int(n)} gevraagde verdelingen passen bij de eisen en de kaarten tot nu toe.')
    if ess < LOW_ESS:
        warnings.append(f'Na weging tellen maar {ess:.0f} verdelingen effectief mee (minder dan {LOW_ESS}): de getallen zijn onzeker.')
    if lay and ess / lay < LOW_FIT:
        warnings.append(f'De kaarten die de tegenspelers speelden passen bij weinig verdelingen: {100 * ess / lay:.0f}% van de '
                        f'verdelingen telt effectief mee.')
    side = 'decl' if st['mover'] in st['side'] else 'def'
    mw = model_warning()
    if mw: warnings.insert(0, mw)
    return dict(model=model_name(), model_warning=mw, mover=st['mover'], viewer=viewer, sees=sees, side=side, need=level + 6,
                contract=f"{level}{strain.replace('N', 'NT')}{'X' * dbl}", declarer=dec, n_requested=int(n), seed=int(seed),
                layouts=lay, ess=round(float(ess), 1), extra_filter=extra is not None, candidates=info.get('candidates'), reused=info.get('reused'),
                timing={k: round(v, 2) for k, v in (info.get('timing') or {}).items()},
                seconds=round(time.time() - t0, 1), seconds_evaluate=round(info['seconds'], 1), cards=cards, warnings=warnings,
                low_ess=LOW_ESS)


def model_warning():
    """A warning when card by card runs on an older model than Vkaart v2."""
    if _loaded is not None:                      # what is in memory; before the first load, what would be loaded
        f = _loaded[0][0] if isinstance(_loaded[0], tuple) else _loaded[0]
    else:
        f = os.path.basename(model_path())
    name = ((_loaded[1] or {}).get('name') or MODEL_NAME) if _loaded is not None else model_name()
    return None if f == CURRENT else f'Let op: per kaart rekent de app met een ouder model ({name}), niet Vkaart 4.'


def status():
    return dict(available=available(), loaded=_net is not None, error=_load_error, file=model_path(), model=model_name(),
                model_warning=model_warning())
