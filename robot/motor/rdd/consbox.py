"""Hand specs (rdd/constraints.py format) to the boxes v10 reads: an interval for HCP and for each suit length.

v10 was trained on boxes from the bid translator: per bid, the 5th to 95th percentile of HCP and of each suit
length over the hands that made it. A spec that is already a box (only hcp and suit lengths) is taken as it stands.
A richer spec (alts, shapes, good, rel, max_suit, hon_doubletons, controls, suit_hcp, cards_yes/cards_no) is
turned into a box the same way the translator does it: random hands that satisfy the whole spec, then per feature
the 5th percentile (rounded down) to the 95th (rounded up). Before this, v10 dropped every field but hcp and len,
so the app's own sets (p-1nt, p-resp-3nt, the BridgeTricks sets), which keep almost everything in alts and shapes,
reached it as no constraint at all.

    from rdd import consbox
    consbox.box(spec)            -> ({'hcp': [lo, hi], 'len': {...}} or None, how)
                                    how: 'box', 'sampled', 'free' (as wide as a random hand), 'none', 'impossible'
                                    (too rare to sample: its outer bounds, or none where they contradict)
    consbox.boxes({seat: spec})  -> ({seat: box}, {seat: how})

v10.3 (17 Dec 2026) reads 12 fields per hand: hcp, the four lengths, points per suit (capped at 10), controls (A 2,
K 1), longest and shortest suit (capped at 3), each as the 5th-95th percentile of the bid translator. box(spec,
ext=True) gives that box, with keys hcp, len, suit_hcp, controls, longest, shortest (and note 'sampled' when it comes
from dealing). Given such a box again, box(.., ext=False) turns it back into exactly the v10 box of the same spec: the
extra fields are dropped and a sampled box as wide as a random hand's (in hcp and lengths) becomes none, as before.
"""
import json, os
import numpy as np

from . import constraints as CN

SUITS = 'SHDC'
BOX_FIELDS = {'hcp', 'len', 'note', 'label'}
EXT_FIELDS = {'suit_hcp', 'controls', 'longest', 'shortest'}          # v10.3
BOX12_FIELDS = BOX_FIELDS | EXT_FIELDS | set(SUITS) | set(SUITS.lower())
N_HANDS = 4000            # hands per spec; enough for stable 5th/95th percentiles
BATCH = 100_000
MAX_DRAWS = 5_000_000     # a spec met by fewer than 200 of these counts as impossible (rarer than 1 in 25,000)
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'consbox_cache.json')
try:
    _CACHE = {k: tuple(v) for k, v in json.load(open(CACHE_FILE)).items()}
except Exception:
    _CACHE = {}


def _is_box(s):
    return set(s) <= BOX_FIELDS


def _sample(s, seed=11):
    """Up to N_HANDS random hands (B, 52 bool) that satisfy spec s, and how many were drawn."""
    rng = np.random.default_rng(seed); got, drawn = [], 0
    n = 0
    while n < N_HANDS and drawn < MAX_DRAWS:
        idx = np.argpartition(rng.random((BATCH, 52)), 13, axis=1)[:, :13]
        H = np.zeros((BATCH, 52), bool); np.put_along_axis(H, idx, True, axis=1)
        ok = CN.clause(CN.Feats(H), s)
        if ok.any():
            got.append(H[ok]); n += int(ok.sum())
        drawn += BATCH
    return (np.concatenate(got)[:N_HANDS] if got else np.zeros((0, 52), bool)), drawn


def _pct(H):
    F = CN.Feats(H)
    q = lambda x: [int(np.floor(np.quantile(x, .05))), int(np.ceil(np.quantile(x, .95)))]
    return {'hcp': q(F.hcp), 'len': {su: q(F.L[:, i]) for i, su in enumerate(SUITS)}}


def _pct12(H):
    """The v10.3 box: _pct plus points per suit, controls, longest and shortest suit, as bidinfo.py (v10.3) counts them."""
    F = CN.Feats(H); b = _pct(H)
    q = lambda x: [int(np.floor(np.quantile(x, .05))), int(np.ceil(np.quantile(x, .95)))]
    P4 = (F.H4 * CN.PTS.reshape(4, 13)).sum(2); ctl = F.H4[:, :, 0].sum(1) * 2 + F.H4[:, :, 1].sum(1)
    b['suit_hcp'] = {su: q(np.minimum(P4[:, i], 10)) for i, su in enumerate(SUITS)}
    b['controls'] = q(ctl); b['longest'] = q(F.L.max(1)); b['shortest'] = q(np.minimum(F.L.min(1), 3))
    b['note'] = 'sampled'
    return b


_FREE = []
_FREE12 = []


def free_box12():
    if not _FREE12:
        _FREE12.append(_pct12(_sample({})[0]))
    return _FREE12[0]


def _covers12(b, f):
    if not _covers(b, f): return False
    w = lambda x, y: x[0] <= y[0] and x[1] >= y[1]
    return (all(w(b['suit_hcp'][su], f['suit_hcp'][su]) for su in SUITS) and w(b['controls'], f['controls'])
            and w(b['longest'], f['longest']) and w(b['shortest'], f['shortest']))


def _is_box12(spec):
    """A v10.3 box given again: keys of a box only, with longest or shortest (fields only box() writes; a user spec
    with controls or suit_hcp is a spec, and is dealt as before)."""
    return isinstance(spec, dict) and set(spec) <= BOX12_FIELDS and bool({'longest', 'shortest'} & set(spec))


def _to_v10(spec):
    """A v10.3 box -> the v10 box of the same spec: hcp and lengths only; a sampled box as wide as a random hand's in
    those is none (the free rule of v10)."""
    s = CN.normalize({k: v for k, v in spec.items() if k not in EXT_FIELDS and k not in ('note', 'label')}) or {}
    out = {}
    if s.get('hcp'): out['hcp'] = [int(s['hcp'][0]), int(s['hcp'][1])]
    if s.get('len'): out['len'] = {k: [int(v[0]), int(v[1])] for k, v in s['len'].items()}
    if not out: return None, 'none'
    if spec.get('note') == 'sampled':
        full = {'hcp': out.get('hcp', [0, 37]), 'len': {su: out.get('len', {}).get(su, [0, 13]) for su in SUITS}}
        if _covers(full, free_box()): return None, 'free'
        return out, 'sampled'
    return out, 'box'


def free_box():
    """The 5th-95th percentile box of an unconstrained hand (4-17 HCP, each suit 1-6)."""
    if not _FREE:
        _FREE.append(_pct(_sample({})[0]))
    return _FREE[0]


def _covers(b, f):
    """Is box b at least as wide as box f in every feature? Such a box tells v10 nothing; in training, hands
    that only passed carried no constraint at all, so it is left out."""
    ok = b['hcp'][0] <= f['hcp'][0] and b['hcp'][1] >= f['hcp'][1]
    return ok and all(b['len'][su][0] <= f['len'][su][0] and b['len'][su][1] >= f['len'][su][1] for su in SUITS)


CACHE_MAX = 5000          # de cache op schijf houdt hoogstens zoveel eisen bij (de oudste gaan eerst)


def _save():
    while len(_CACHE) > CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    try:
        tmp = CACHE_FILE + '.tmp'
        json.dump({k: list(v) for k, v in _CACHE.items()}, open(tmp, 'w'))
        os.replace(tmp, CACHE_FILE)
    except Exception:
        pass


def _plain_and(s):
    """An 'and' of plain boxes ({'alts': [[box], [box], ...]}) as one box, or None if s is not that."""
    g = s.get('alts')
    if set(s) != {'alts'} or not g or not all(len(x) == 1 and _is_box(x[0]) for x in g):
        return None
    out = {}
    for (b,) in g:
        if b.get('hcp'):
            h = out.get('hcp', [0, 37]); out['hcp'] = [max(h[0], b['hcp'][0]), min(h[1], b['hcp'][1])]
        for su, v in (b.get('len') or {}).items():
            L = out.setdefault('len', {}); h = L.get(su, [0, 13]); L[su] = [max(h[0], v[0]), min(h[1], v[1])]
    return out


def box(spec, ext=False):
    """(box, how) for one hand spec; ext=True: the v10.3 box with 12 fields."""
    if _is_box12(spec):
        if not ext:
            return _to_v10(spec)
        out = {k: json.loads(json.dumps(v)) for k, v in spec.items() if k != 'label'}
        return out, ('sampled' if spec.get('note') == 'sampled' else 'box')
    s = CN.normalize(spec)
    if not s:
        return None, 'none'
    pa = _plain_and(s)
    if pa is not None:
        s = CN.normalize(pa) or {}
        if not s:
            return None, 'none'
    if _is_box(s):
        out = {}
        if s.get('hcp'): out['hcp'] = [int(s['hcp'][0]), int(s['hcp'][1])]
        if s.get('len'): out['len'] = {k: [int(v[0]), int(v[1])] for k, v in s['len'].items()}
        return out, 'box'
    key = ('x|' if ext else '') + json.dumps(s, sort_keys=True)
    if key not in _CACHE:
        H, drawn = _sample(s)
        if len(H) < 200:                      # too rare to estimate: the outer bounds of the spec (constraints.public_box),
            ob = CN.public_box(s)             # or none at all where those bounds contradict each other
            bad = ob and ((ob.get('hcp') and ob['hcp'][0] > ob['hcp'][1]) or any(v[0] > v[1] for v in (ob.get('len') or {}).values()))
            _CACHE[key] = (None if bad else ob, 'impossible')
        elif ext:
            b = _pct12(H)
            _CACHE[key] = (None, 'free') if _covers12(b, free_box12()) else (b, 'sampled')
        else:
            b = _pct(H)
            _CACHE[key] = (None, 'free') if _covers(b, free_box()) else (b, 'sampled')
        _save()
    b, how = _CACHE[key]
    return (json.loads(json.dumps(b)) if b else None), how


def boxes(cons):
    """{seat: spec} or {'seats': {...}} -> ({seat: box}, {seat: how}); seats without a constraint are left out."""
    if not cons:
        return {}, {}
    seats = cons.get('seats', cons) if isinstance(cons, dict) else {}
    out, how = {}, {}
    for k, v in seats.items():
        b, h = box(v)
        seat = str(k).upper()[:1]
        how[seat] = h
        if b: out[seat] = b
    return out, how
