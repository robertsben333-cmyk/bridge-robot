"""Constraints on hands, evaluated on many candidate deals at once.

A hand spec (one seat) is a dict; every field is optional:
  hcp            [lo, hi]                      high card points
  len            {"S": [lo, hi], ...}          suit lengths
  shapes         ["4333", "4432", ...]         pattern, lengths sorted from long to short
  max_suit       n                             longest suit at most n cards
  hon_doubletons true                          every doubleton holds an honour (A, K, Q or J)
  good           {"len": 5, "top": 2, "of": "AKQJ", "suits": "SHDC", "need": true}
                 some suit among `suits` with at least `len` cards holding at least `top` of the cards in `of`;
                 need false: no such suit. A list of these means all of them.
  rel            ["D>=C", "S<H", ...]           length relations between suits
  controls       [lo, hi]                      ace 2, king 1
  suit_hcp       {"S": [lo, hi], ...}          points in one suit
  cards_yes      ["SA", ...] / cards_no        cards the hand must / must not hold
  alts           [spec, ...]                   the hand must also satisfy at least one of these (an "or");
                 [[spec, ...], [spec, ...]] means one of each group (an "and" of several "or"s)
  not            [spec, ...]                   the hand may satisfy none of these (excluded hand types)
  freq           "1N P 2C"                     auction prefix: hands weighted by how often vugraph had them (bidfreq.py)
The older short form {"hcp": [..], "S": [..]} is read as lengths.

A deal spec: {"seats": {"N": spec, ...}, "pairs": [{"seats": "EW", "hcp": [25, 30]},
                                                  {"seats": "EW", "suit": "H", "len": [8, 13]}]}
"""
import re
import numpy as np

SEATS = 'NESW'; SUITS = 'SHDC'; RANKS = 'AKQJT98765432'
PTS = np.array([[4, 3, 2, 1] + [0] * 9] * 4, np.int16).reshape(52)
CTRL = np.array([[2, 1] + [0] * 11] * 4, np.int16).reshape(52)
FIELDS = {'hcp', 'len', 'shapes', 'max_suit', 'hon_doubletons', 'good', 'rel', 'controls', 'suit_hcp', 'cards_yes',
          'cards_no', 'alts', 'not', 'note', 'label', 'freq'}


def card_ix(c):
    return SUITS.index(c[0]) * 13 + RANKS.index(c[1])


def normalize(spec):
    """Accept the short form and drop empty fields. Returns None for no constraint."""
    if not spec:
        return None
    s = dict(spec)
    lens = dict(s.get('len') or {})
    for su in SUITS:
        for k in (su, su.lower()):
            if k in s:
                v = s.pop(k)
                if v: lens[su] = v
    s['len'] = {k: v for k, v in lens.items() if v and list(v) != [0, 13]}
    if s.get('hcp') and list(s['hcp']) == [0, 37]: s.pop('hcp')
    if s.get('alts'):
        groups = s['alts'] if isinstance(s['alts'][0], list) else [s['alts']]
        s['alts'] = [[normalize(a) or {'_any': True} for a in g] for g in groups if g]
    if s.get('not'):                      # an empty excluded type would exclude every hand: dropped
        s['not'] = [n for n in (normalize(a) for a in s['not']) if n]
    out = {k: v for k, v in s.items() if k in FIELDS and v not in (None, [], {}, '', False)}
    return out or None


def is_free(spec):
    return normalize(spec) is None


class Feats:
    """Hand features for a batch of candidate hands given as a (B, 52) boolean matrix."""

    def __init__(self, H):
        self.H = H; self.H4 = H.reshape(-1, 4, 13)
        self.L = self.H4.sum(2).astype(np.int16)
        self.hcp = (H * PTS).sum(1)
        self._shape = None

    @property
    def shape(self):
        if self._shape is None:
            o = -np.sort(-self.L, axis=1).astype(np.int32)
            self._shape = o[:, 0] * 1000 + o[:, 1] * 100 + o[:, 2] * 10 + o[:, 3]
        return self._shape


_REL = re.compile(r'^\s*([SHDC])\s*(>=|<=|>|<|=)\s*([SHDC])\s*$')


def _range(x, v):
    return (x >= v[0]) & (x <= v[1])


def clause(F, s):
    """Boolean mask of hands satisfying the fields of spec s (alts included)."""
    B = F.H.shape[0]; ok = np.ones(B, bool)
    if not s or s.get('_any'):
        return ok
    if 'hcp' in s: ok &= _range(F.hcp, s['hcp'])
    for su, v in (s.get('len') or {}).items():
        ok &= _range(F.L[:, SUITS.index(su)], v)
    if s.get('shapes'):
        codes = np.array([int(str(x).replace('-', '')) for x in s['shapes']], np.int32)
        ok &= np.isin(F.shape, codes)
    if s.get('max_suit') is not None: ok &= F.L.max(1) <= int(s['max_suit'])
    if s.get('hon_doubletons'):
        hon = F.H4[:, :, :4].any(2)
        ok &= ~((F.L == 2) & ~hon).any(1)
    goods = s.get('good')
    if goods:
        for g in (goods if isinstance(goods, list) else [goods]):
            of = [RANKS.index(r) for r in g.get('of', 'AKQJ')]
            suits = [SUITS.index(x) for x in g.get('suits', SUITS)]
            have = np.zeros(B, bool)
            for si in suits:
                top = F.H4[:, si, of].sum(1) if of else np.zeros(B, int)
                have |= (F.L[:, si] >= int(g.get('len', 5))) & (top >= int(g.get('top', 2)))
            ok &= have if g.get('need', True) else ~have
    for r in s.get('rel') or []:
        m = _REL.match(r)
        if not m: raise ValueError(f'relation "{r}" not understood (example: D>=C)')
        a, op, b = F.L[:, SUITS.index(m.group(1))], m.group(2), F.L[:, SUITS.index(m.group(3))]
        ok &= {'>=': a >= b, '<=': a <= b, '>': a > b, '<': a < b, '=': a == b}[op]
    if 'controls' in s: ok &= _range((F.H * CTRL).sum(1), s['controls'])
    for su, v in (s.get('suit_hcp') or {}).items():
        si = SUITS.index(su); ok &= _range((F.H4[:, si, :4] * np.array([4, 3, 2, 1])).sum(1), v)
    for c in s.get('cards_yes') or []: ok &= F.H[:, card_ix(c)]
    for c in s.get('cards_no') or []: ok &= ~F.H[:, card_ix(c)]
    if s.get('alts'):                     # groups of alternatives: one of each group must hold
        groups = s['alts'] if isinstance(s['alts'][0], list) else [s['alts']]
        for g in groups:
            any_ = np.zeros(B, bool)
            for a in g:
                any_ |= clause(F, a)
            ok &= any_
    for a in s.get('not') or []:          # excluded hand types
        ok &= ~clause(F, a)
    return ok


def check_hand(spec, cards):
    """Does one hand (list of cards) satisfy the spec? For tests and the editor's preview."""
    H = np.zeros((1, 52), bool); H[0, [card_ix(c) for c in cards]] = True
    return bool(clause(Feats(H), normalize(spec) or {})[0])


def parse_deal_spec(constraints):
    """{'seats': {...}, 'pairs': [...]} or the older {seat: spec} -> (seat specs, pairs)."""
    if not constraints:
        return {}, []
    if 'seats' in constraints or 'pairs' in constraints:
        seats, pairs = constraints.get('seats') or {}, constraints.get('pairs') or []
    else:
        seats, pairs = constraints, []
    specs = {}
    for k, v in seats.items():
        n = normalize(v)
        if n: specs[k.upper()[:1]] = n
    return specs, [p for p in pairs if p and p.get('seats')]


def pair_mask(feats, p):
    a, b = p['seats'].upper()[0], p['seats'].upper()[1]
    fa, fb = feats[a], feats[b]; ok = np.ones(fa.H.shape[0], bool)
    if p.get('hcp'): ok &= _range(fa.hcp + fb.hcp, p['hcp'])
    if p.get('suit'):
        si = SUITS.index(p['suit']); ok &= _range(fa.L[:, si] + fb.L[:, si], p.get('len') or [0, 13])
    return ok


# ------------------------------------------------------------------ what the model (v10) can read of a spec
MODEL_FIELDS = {'hcp', 'len', 'shapes', 'max_suit', 'alts'}


def _box(s):
    """Outer bounds [lo, hi] for points and the four suit lengths that every hand satisfying spec s lies within:
    points and lengths, the lengths a set of patterns allows, the longest suit, and per group of alternatives the
    outer bounds of its alternatives. Fields that a box cannot express (excluded types, cards, relations, ...) are
    left out, so the box is never narrower than the spec."""
    lo = np.array([0, 0, 0, 0, 0]); hi = np.array([37, 13, 13, 13, 13])
    if not s or s.get('_any'):
        return lo, hi
    if s.get('hcp'): lo[0], hi[0] = max(lo[0], s['hcp'][0]), min(hi[0], s['hcp'][1])
    for su, v in (s.get('len') or {}).items():
        i = 1 + SUITS.index(su); lo[i], hi[i] = max(lo[i], v[0]), min(hi[i], v[1])
    if s.get('shapes'):
        ds = [int(d) for x in s['shapes'] for d in str(x).replace('-', '')]
        if ds: lo[1:] = np.maximum(lo[1:], min(ds)); hi[1:] = np.minimum(hi[1:], max(ds))
    if s.get('max_suit') is not None: hi[1:] = np.minimum(hi[1:], int(s['max_suit']))
    if s.get('alts'):
        groups = s['alts'] if isinstance(s['alts'][0], list) else [s['alts']]
        for g in groups:
            bs = [_box(a) for a in g]
            glo = np.min([b[0] for b in bs], 0); ghi = np.max([b[1] for b in bs], 0)
            lo = np.maximum(lo, glo); hi = np.minimum(hi, ghi)
    return lo, hi


def public_box(spec):
    """The spec as v10 reads it: {'hcp': [lo, hi], 'len': {'S': [lo, hi], ...}} with only the bounds that are not
    free, or None."""
    s = normalize(spec)
    if not s:
        return None
    lo, hi = _box(s); out = {}
    if (lo[0], hi[0]) != (0, 37): out['hcp'] = [int(lo[0]), int(hi[0])]
    L = {su: [int(lo[1 + i]), int(hi[1 + i])] for i, su in enumerate(SUITS) if (lo[1 + i], hi[1 + i]) != (0, 13)}
    if L: out['len'] = L
    return out or None


def not_read(spec):
    """Fields of a spec that v10 cannot read (it reads only points and lengths); alts counts as partly read."""
    s = normalize(spec) or {}
    out = sorted(k for k in s if k not in MODEL_FIELDS and k not in ('note', 'label', 'freq'))
    if s.get('alts'): out.append('alts')
    for g in (s.get('alts') or []):
        for a in (g if isinstance(g, list) else [g]):
            out += [k for k in not_read(a) if k not in out]
    return sorted(set(out))


def model_cons(*constraints, ext=True):
    """Per seat what v10 reads, from one or more deal specs (what the bidding showed, public to the table): the specs
    of a seat combined (all must hold), then turned into the box v10 was trained on, the 5th-95th percentile of points
    and suit lengths over the hands the spec allows (consbox.py; as the bid translator built its boxes). A spec that
    is already a box is taken as it stands; a spec almost no hand satisfies falls back to its outer bounds
    (public_box). A hand whose box is as wide as a random hand's gets none, as in training. Returns ({seat: box} or
    None, fields not read): every field shapes the sample, so nothing is left unread.
    ext=True (default since v10.3): boxes with 12 fields (consbox.py); v10 and Vkaart v2 ask ext=False, and get exactly
    the v10 box, also when given a 12-field box made earlier."""
    from . import consbox as CB
    per, freq = {}, {}
    for c in constraints:
        if not c: continue
        seats = (c.get('seats') or {}) if ('seats' in c or 'pairs' in c) else c
        from . import bidfreq as BF           # the auction's weights travel along with the box (21 Dec 2026)
        for k, v in seats.items():
            if isinstance(v, dict) and BF.known(v.get('freq')): freq.setdefault(k.upper()[:1], v['freq'])
        seats = {k: {a: b for a, b in v.items() if a != 'freq'} if isinstance(v, dict) else v for k, v in seats.items()}
        for k, v in seats.items():            # a 12-field box (v10.3) as it stands: normalize would drop longest/shortest
            if CB._is_box12(v): per.setdefault(k.upper()[:1], []).append(v)
        specs, _ = parse_deal_spec({k: v for k, v in seats.items() if not CB._is_box12(v)})
        for seat, sp in specs.items():
            per.setdefault(seat, []).append(sp)
    out = {}
    for seat, sps in per.items():
        spec = sps[0] if len(sps) == 1 else {'alts': [[x] for x in sps]}
        b, _how = CB.box(spec, ext=ext)
        if b: out[seat] = dict(b, freq=freq[seat]) if seat in freq else b
    return (out or None), []
