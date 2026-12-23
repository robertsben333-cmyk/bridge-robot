"""Inference path of the realistic DD model, taken from phase3.py and dd_suite.py without changing any computation.

The feature step calls the original functions in rdd/_vendor (copied unchanged from the training code) in the same
order as phase3.main: encode, encode_auction, encode_lead, then plan, complexity, card-only DD (ddalt, v9) and the
lead table, each only when the model was trained with it. A new feature block is one entry in `feature_blocks`.
"""
import contextlib, importlib, io, json, os, sys, threading, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '_vendor'))
import dd_suite as V                                    # noqa: E402  (original training code)
import phase3 as V3                                     # noqa: E402
import consfeat as _CF                                  # noqa: E402


def _expect_fast(rng, unk, k, boxes, tries):
    """consfeat._expect with the same random numbers and the same result, about five times faster. The original sorts
    every row of draws (argsort) and takes 13 cards per hand from the order; only which hand a card lands in matters,
    and that follows from where its number falls between the 13th, 26th, ... smallest of its row.
    Lengths and points per hand are then one matrix product (exact: small whole numbers). consfeat.py itself stays as trained (rdd/_vendor);
    tests/test_fast_equal.py checks both give the same numbers."""
    SUIT52, PTS52 = _CF.SUIT52, _CF.PTS52
    m = len(unk); nsu = np.bincount(SUIT52[unk], minlength=4); hc = PTS52[unk].sum()
    if all(b is None for b in boxes) or m != 13 * k:
        return np.tile(nsu / k, (k, 1)).astype(float), np.full(k, hc / k), 1.0
    r = rng.random((tries, m))
    th = np.sort(r, axis=1)                             # the 13th, 26th, ... smallest number of each row
    g = np.zeros((tries, m), np.int8)                   # the hand each card goes to: 0 .. k-1
    for j in range(1, k):
        g += r > th[:, 13 * j - 1:13 * j]
    onehot = (SUIT52[unk][:, None] == np.arange(4)).astype(np.float64); pts = PTS52[unk].astype(np.float64)
    ok = np.ones(tries, bool); L, P = [], []
    for j in range(k):
        inj = (g == j).astype(np.float64)               # small whole numbers: exact in floating point
        Lj = (inj @ onehot).astype(np.int64); Pj = (inj @ pts).astype(np.int64)
        if boxes[j] is not None:
            lo, hi = boxes[j]; F = np.column_stack([Pj, Lj])
            ok &= ((F >= lo) & (F <= hi)).all(1)
        L.append(Lj); P.append(Pj)
    na = int(ok.sum())
    if na < 20:
        return np.tile(nsu / k, (k, 1)).astype(float), np.full(k, hc / k), np.nan
    return np.stack([l[ok].mean(0) for l in L]), np.array([p[ok].mean() for p in P]), na / tries


_CF._expect_orig = getattr(_CF, '_expect_orig', _CF._expect)
if not os.environ.get('RDD_SLOW_EVAL'):
    _CF._expect = _expect_fast

import consfeat103 as _CF3                              # noqa: E402  (v10.3: boxes with 12 fields, as trained)


def _expect_fast103(rng, unk, k, boxes, tries):
    """consfeat103._expect with the same random numbers and the same result (as _expect_fast for v10): which hand a card
    lands in follows from where its number falls between the 13th, 26th, ... smallest of its row; lengths, points,
    points per suit and controls per hand are matrix products of small whole numbers (exact)."""
    SUIT52, PTS52, CTL52 = _CF3.SUIT52, _CF3.PTS52, _CF3.CTL52
    m = len(unk); nsu = np.bincount(SUIT52[unk], minlength=4); hc = PTS52[unk].sum()
    psu = np.bincount(SUIT52[unk], weights=PTS52[unk], minlength=4)
    flat = (np.tile(nsu / k, (k, 1)).astype(float), np.full(k, hc / k), np.tile(psu / k, (k, 1)).astype(float))
    if all(b is None for b in boxes) or m != 13 * k:
        return (*flat, 1.0)
    r = rng.random((tries, m))
    th = np.sort(r, axis=1)
    g = np.zeros((tries, m), np.int8)
    for j in range(1, k):
        g += r > th[:, 13 * j - 1:13 * j]
    onehot = (SUIT52[unk][:, None] == np.arange(4)).astype(np.float64); pts = PTS52[unk].astype(np.float64)
    ptsu = onehot * pts[:, None]; ctl = CTL52[unk].astype(np.float64)
    ok = np.ones(tries, bool); L, P, Q = [], [], []
    for j in range(k):
        inj = (g == j).astype(np.float64)
        Lj = (inj @ onehot).astype(np.int64); Pj = (inj @ pts).astype(np.int64); Qj = (inj @ ptsu).astype(np.int64)
        if boxes[j] is not None:
            lo, hi = boxes[j]
            F = np.column_stack([Pj, Lj, np.minimum(Qj, 10), (inj @ ctl).astype(np.int64), Lj.max(1), np.minimum(Lj.min(1), 3)])
            ok &= ((F >= lo) & (F <= hi)).all(1)
        L.append(Lj); P.append(Pj); Q.append(Qj)
    na = int(ok.sum())
    if na < 20:
        return (*flat, np.nan)
    return (np.stack([l[ok].mean(0) for l in L]), np.array([p[ok].mean() for p in P]), np.stack([q[ok].mean(0) for q in Q]), na / tries)


_CF3._expect_orig = getattr(_CF3, '_expect_orig', _CF3._expect)
if not os.environ.get('RDD_SLOW_EVAL'):
    _CF3._expect = _expect_fast103

from . import deal as DL                                # noqa: E402

CLASSES = np.array(V.CLASSES)
LABELS = os.path.join(HERE, 'data', 'suit_combination_labels_8.csv')
# per suit and East/West layout: what the single dummy line takes (suitlayout8.py); for models trained with --layout
LAYOUT = os.environ.get('RDD_LAYOUT', os.path.join(HERE, 'data', 'suit_layout_8.npz'))
# v9 (rdd v9 verificatie): single dummy lines after the opening lead (suitprior.py) and the leader's expected length in
# the led suit by cards North/South hold there and rank led (v9feat.lead_lengths on vugraph)
PRIOR = os.environ.get('RDD_PRIOR', os.path.join(HERE, 'data', 'suitprior.npz'))
LEADLEN = os.path.join(HERE, 'data', 'lead_lengths_v9.npy')
SHIM = os.path.join(HERE, '_shim')
ROOT = os.path.dirname(HERE)
WEIGHTS = os.environ.get('RDD_WEIGHTS', os.path.join(ROOT, 'weights'))

DEFAULT_MODELS = {
    'auction': {'weights': 'model_deep_auction_plan_mix.pt', 'checks': 'checks_deep_auction_plan_mix.json',
                'recal': 'recal_deep_auction_plan_mix.json'},
    'no_auction': {'weights': 'model_no_auction.pt', 'checks': 'checks_no_auction.json'},
    'view': {'weights': 'model_view_noauction.pt', 'checks': 'checks_view_noauction.json'},      # declarer's view (view.py)
    'v9': {'weights': 'model_v9.pt', 'checks': 'checks_v9.json'},          # kleurlijn + sdline + v9 features (11 dec 2026)
    'v9a': {'weights': 'model_v9a.pt', 'checks': 'checks_v9a.json'},       # v9 with the auction (11 dec 2026)
    'v9r': {'weights': 'model_v9r.pt', 'checks': 'checks_v9r.json'},       # v9 with restraints instead of the auction
    'cons': {'weights': 'model_v10.pt', 'checks': 'checks_v10.json'},     # v10: constraints per hand instead of the auction
}


# ------------------------------------------------------------------ double dummy (endplay = DDS 2.9, as in training)
def _ckey(c):
    return c.suit.name[0].upper() + c.rank.name[-1]


def _lead_values(vals, hand, leader_cards):
    """vugraph_pipeline.lead_value for every card the leader holds: a card DDS left out takes the value of a touching
    card (above first, then below)."""
    held_by_suit = {s: {c[1] for c in leader_cards if c[0] == s} for s in DL.SUITS}
    out = {}
    for card in leader_cards:
        v = vals.get(card)
        if v is None:
            s, ri = card[0], DL.RANKS.index(card[1]); held = held_by_suit[s]
            for rng in (range(ri - 1, -1, -1), range(ri + 1, 13)):
                for k in rng:
                    if s + DL.RANKS[k] in vals: v = vals[s + DL.RANKS[k]]; break
                    if DL.RANKS[k] not in held: break
                if v is not None: break
        out[card] = v
    return out


def lead_tables(items):
    """items: list of (hands, declarer, strain). Returns per item (dd, {card: declarer's DD tricks after that lead}).
    DDS 2.9 through ctypes (rdd/dds.py): the solver endplay's solve_board used in the pipeline, with the cards DDS
    reports as equal expanded, which is what vugraph_pipeline.lead_value does for touching cards."""
    from . import dds
    return dds.lead_tables(items)


# ------------------------------------------------------------------ rows in the layout of clean.pkl
def make_rows(cases):
    """cases: list of dicts with hands, level, strain, dbl, declarer, vul (LIN code), scoring (I/P/B), auction,
    dealer and optionally dd and lead_dd (else solved here). Returns a DataFrame with the clean.pkl columns that the
    encoders read."""
    need_dd = [i for i, c in enumerate(cases) if c.get('lead_dd') is None]
    solved = dict(zip(need_dd, lead_tables([(cases[i]['hands'], cases[i]['declarer'], cases[i]['strain']) for i in need_dd]))) if need_dd else {}
    rows = []
    for i, c in enumerate(cases):
        hands, dec, need = c['hands'], c['declarer'], c['level'] + 6
        r = dict(deal_pbn=DL.to_pbn_lin(hands), level=c['level'], strain=c['strain'], declarer=dec, dbl=c['dbl'],
                 vul=c['vul'], scoring=c['scoring'], auction=c.get('auction'), dealer=c.get('dealer'), lead=None,
                 seg=c.get('seg', 87955), cons=c.get('constraints'))
        if i in solved:
            dd, ld = solved[i]
            r['dd'] = dd
            r['leads_beating'] = sum(1 for v in ld.values() if v is not None and v < need)
            r['lead_dd'] = ' '.join(f'{k}:{v}' for k, v in ld.items() if v is not None)
        else:
            r['dd'], r['leads_beating'], r['lead_dd'] = c['dd'], c['leads_beating'], c['lead_dd']
        for si, s in enumerate(DL.SUITS):
            r[f'hold_{s}'] = c['hold'][s] if c.get('hold') else DL.holding_key(hands, dec, si)
        rows.append(r)
    df = pd.DataFrame(rows)
    # derived columns exactly as dd_suite.clean
    df['nt'] = (df['strain'] == 'N').astype(int)
    df['denom'] = np.where(df['strain'] == 'N', 'NT', np.where(df['strain'].isin(['S', 'H']), 'major', 'minor'))
    df['scoring_label'] = df['scoring'].map({'I': 'IMPs', 'P': 'matchpoints', 'B': 'board-a-match'}).fillna('other')
    df['decl_vul'] = [V.decl_vul(v, d) for v, d in zip(df['vul'], df['declarer'])]
    df['need'] = df['level'] + 6
    df['margin'] = df['dd'] - df['need']
    return df


# ------------------------------------------------------------------ card-only DD features (ddalt.py, version 9)
DDALT_COLS = ['rightside', 'tempo_dummy', 'tempo_decl', 'swap', 'swap_right', 'swap_abs']


def ddalt_features(df, cols=''):
    """Per row the ddalt.py columns (one-strain tables, swapped defenders, DD-line walk), in ddalt.pkl's column order,
    filtered by prefixes as in the training patch (--ddalt_cols)."""
    import ddalt as A
    from endplay.types import Deal
    rows = []
    for pbn, dec, st in zip(df['deal_pbn'], df['declarer'], df['strain']):
        d = Deal(pbn); side = 'NS' if dec in 'NS' else 'EW'
        t = A.tables([d], keep=st)[0]; ts = A.tables([A.swapped(d, side)], keep=st)[0]
        den = A.D[st]; base = t[den, A.P[dec]]; right = t[den, A.P[A.PARTNER[dec]]]; sw = ts[den, A.P[dec]] - base
        f = [right - base, 13 - t[den, A.P[A.LHO[dec]]] - base, 13 - t[den, A.P[A.RHO[dec]]] - base,
             sw, ts[den, A.P[A.PARTNER[dec]]] - right, abs(sw)]
        rows.append(f + list(A.walk((pbn, dec, st))))
    X = pd.DataFrame(np.array(rows, np.float32), columns=DDALT_COLS + A.WCOLS)
    return X[[c for c in X.columns if not cols or c.startswith(tuple(cols.split(',')))]]


# ------------------------------------------------------------------ single dummy lines per deal (sdline.py, v9feat.py)
def _endplay():
    """sdline.py solves deals with endplay; where it cannot be imported, rdd/_shim/endplay stands in (as in options.py)."""
    try:
        from . import dds as _DDS
        if os.environ.get('RDD_FORCE_SHIM') or _DDS.backend() == 'macroxue':
            raise ImportError('stand-in: double dummy through rdd/dds.py')
        importlib.import_module('endplay.dds')
    except ImportError:
        for k in [k for k in sys.modules if k == 'endplay' or k.startswith('endplay.')]:
            del sys.modules[k]
        if SHIM not in sys.path:
            sys.path.insert(0, SHIM)


_SD_HOOK = threading.local()      # per thread: what the endplay stand-in's solve_board does inside sdline_features


def _sd_cache():
    """An empty sdline cache: every row is solved here, as the probe deals were in training."""
    buf = io.BytesIO()
    np.savez(buf, key=np.array(['-']), pall=np.ones(1, np.float32), dd=np.zeros(1, np.int8), dd_sw=np.zeros(1, np.int8),
             ddl=np.full((1, 52), -1, np.int8), ddl_sw=np.full((1, 52), -1, np.int8))
    buf.seek(0)
    return buf


def _shim_dds():
    """endplay.dds when it is the stand-in (rdd/_shim), with a solve_board that a thread can redirect; else None."""
    import endplay.dds as ED
    if not os.path.abspath(getattr(ED, '__file__', '')).startswith(os.path.abspath(SHIM)):
        return None
    if not getattr(ED.solve_board, '_rdd_hook', False):
        orig = ED.solve_board

        def solve_board(deal):
            h = getattr(_SD_HOOK, 'f', None)
            return h(deal) if h is not None else orig(deal)
        solve_board._rdd_hook = True; solve_board._orig = orig
        ED.solve_board = solve_board
    return ED


def _shim_key(D):
    p = D.position()
    return tuple(tuple(sorted(p['remain'][s])) for s in 'NESW') + (p['strain'], p['first'], tuple(p['trick']))


def sdline_features(df):
    """sdline.sd_features for every row (Ls (n,4,13), Cs (n,3), I), solved here: an empty cache stands in for the
    training cache, so every row goes through sdline.solve_key as the probe deals did in training.

    solve_key solves a deal with swapped defender cards one at a time (about 70 ms each). With the endplay stand-in
    the rows run twice: a first pass only collects those deals, DDS solves them as one batch on all cores, and the
    second pass, which gives the features, reads them from that batch. Same numbers; the suit solver's own steps are
    cached between the passes."""
    _endplay()
    import sdline as SL
    SL.trim()                                       # keep the suit solver's caches bounded in a long-running app
    ED = None if os.environ.get('RDD_SLOW_EVAL') else _shim_dds()
    if ED is None:
        return SL.sd_features(df, LAYOUT, _sd_cache())
    from . import dds as DDS
    from endplay.types import Card
    want = {}

    def collect(D):
        want.setdefault(_shim_key(D), D.position()); return []
    _SD_HOOK.f = collect
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            SL.sd_features(df, LAYOUT, _sd_cache())
    finally:
        _SD_HOOK.f = None
    got = dict(zip(want, DDS.solve(list(want.values()), label='double dummy: kleurlijnen'))) if want else {}

    def lookup(D):
        r = got.get(_shim_key(D))
        return [(Card(c), v) for c, v in r.items()] if r is not None else ED.solve_board._orig(D)
    _SD_HOOK.f = lookup
    try:
        return SL.sd_features(df, LAYOUT, _sd_cache())
    finally:
        _SD_HOOK.f = None


class _SortedTable:
    """The suitprior table as sorted byte keys with a dict-like get(): the same values as v9feat.init's dict
    (z['feat'].tolist()), in about a fifth of the memory."""

    def __init__(self, path):
        z = np.load(path); k = np.char.encode(z['key'], 'ascii'); o = np.argsort(k)
        self.k, self.f = k[o], z['feat'][o]

    def get(self, key, default=None):
        b = key.encode('ascii'); i = int(np.searchsorted(self.k, b))
        return self.f[i].tolist() if i < len(self.k) and self.k[i] == b else default


_V9_LOCK = threading.Lock()


def v9_tables():
    """Load v9feat's tables once (2-3 s); the server's start-up thread calls this so the first analysis need not."""
    import v9feat as VF
    with _V9_LOCK:
        if 'EL' not in VF.G_:
            for f in (LAYOUT, PRIOR, LEADLEN):
                if not os.path.exists(f):
                    raise FileNotFoundError(f'v9 needs {f}')
            z = np.load(LAYOUT); VF.G_['T'] = dict(zip(z['key'].tolist(), z['feat'].tolist()))
            VF.G_['P'] = _SortedTable(PRIOR); VF.G_['EL'] = np.load(LEADLEN)
    return VF


def v9_features(df, I):
    """v9feat.v9_features for every row, computed here with v9feat.one (no cache): S block (n,4,43), C block (n,2)."""
    VF = v9_tables()
    args = zip(df['deal_pbn'].values, df['declarer'].values, df['need'].values.astype(int), df['dd'].values.astype(int),
               I['ddl'].astype(int), I['ddl_sw'].astype(int))
    out = [VF.one(a) for a in args]
    U, D, R, G = (np.stack([o[j] for o in out]) for j in range(4))
    return np.concatenate([U, D, G.reshape(len(df), 4, 39)], 2), R


# ------------------------------------------------------------------ network (phase3.Net, unchanged apart from passing heads/layers)
def build_net(din, dc, d, auction, heads, layers):
    import torch, torch.nn as nn
    L_MAX, N_CALL = V3.L_MAX, V3.N_CALL

    class Net(nn.Module):
        def __init__(s, din, dc, d, auction):
            super().__init__(); s.auction = auction
            s.suit = nn.Sequential(nn.Linear(din, d), nn.GELU(), nn.Linear(d, d))      # shared suit encoder
            s.ctx = nn.Sequential(nn.Linear(dc, d), nn.GELU(), nn.Linear(d, d))
            s.typ = nn.Parameter(torch.zeros(4, d))                                    # ctx, suit, auction start, call
            if auction:
                s.sid = nn.Embedding(5, d)                                             # strain identity S H D C N
                s.call = nn.Embedding(N_CALL, d, padding_idx=0); s.seat = nn.Embedding(4, d); s.cpos = nn.Embedding(L_MAX, d)
            s.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True),
                                         layers, enable_nested_tensor=False)
            s.h_res = nn.Linear(d, 7); s.h_loss = nn.Linear(d, 3); s.h_lead = nn.Linear(d, 13); s.h_gift = nn.Linear(d, 3)
            s.h_cond = nn.Linear(d, 13 * 7)                                            # tricks after each lead, relative to DD after it
        def forward(s, xs, xc, ac=None, ase=None):
            B_ = xs.shape[0]
            tc = (s.ctx(xc) + s.typ[0]).unsqueeze(1); tsu = s.suit(xs) + s.typ[1]
            seq, mask = [tc, tsu], None
            if s.auction:
                tsu = tsu + s.sid.weight[:4]; seq[1] = tsu
                L = int(max(1, (ac > 0).sum(1).max().item())); ac, ase = ac[:, :L], ase[:, :L]
                bid = (ac >= 4) & (ac <= 38); strain = torch.where(bid, (ac - 4) % 5, torch.zeros_like(ac))
                pos = torch.arange(L, device=ac.device).expand(B_, L)
                tcall = s.call(ac) + s.seat(ase) + s.cpos(pos) + s.typ[3] + s.sid(strain) * bid.unsqueeze(-1)
                seq += [s.typ[2].expand(B_, 1, -1), tcall]
                mask = torch.cat([torch.zeros(B_, 6, dtype=torch.bool, device=ac.device), ac == 0], 1)
            h = s.tf(torch.cat(seq, 1), src_key_padding_mask=mask)
            return (s.h_res(h[:, 0]), s.h_loss(h[:, 1:5]), s.h_lead(h[:, 1:5]).reshape(B_, 52), s.h_gift(h[:, 0]),
                    s.h_cond(h[:, 1:5]).reshape(B_, 52, 7))

    return Net(din, dc, d, auction)


class Model:
    """One trained network plus the feature settings it was trained with."""

    def __init__(self, name, weights, checks, lab, heads=None, ddalt_cols=None, state=None, recal=None):
        import torch
        self.name = name
        # vector recalibration of P (recal.py): w[0] = log temperature, w[1:] = shifts for classes -2..+3
        rc = json.load(open(recal)) if recal and os.path.exists(recal) else {}
        self.recal = np.asarray(rc['vector'], dtype=np.float64) if 'vector' in rc else None
        ck = json.load(open(checks)) if checks and os.path.exists(checks) else {}
        sd = state if state is not None else torch.load(weights, map_location='cpu', weights_only=True)
        self.auction = int(ck.get('auction', 'sid.weight' in sd))
        self.plan, self.lead_mix, self.cx = int(ck.get('plan', 0)), int(ck.get('lead_mix', 0)), int(ck.get('cx', 0))
        self.layout = int(ck.get('layout', 0))
        self.view = int(ck.get('view', 0))          # declarer's view: East/West hidden (rdd leiderzicht)
        self.sdline, self.v9 = int(ck.get('sdline', 0)), int(ck.get('v9', 0))      # rdd v9 verificatie
        self.restr = int(ck.get('restr', 0))      # restraints from the hands instead of the auction (rdd v9 restraints)
        self.cons = int(ck.get('cons', 0))        # v10: constraints per hand (consfeat.py, df['cons']) instead of the auction
        self.cons_ignored = []
        # v10.3: trained with the grouped table results (patch_groups.py): 12-field boxes (consfeat103) and the field level
        # as two context columns at the end of C (level/2, known); the level of play then goes in as input (level.py)
        self.grp = int(ck.get('grp', 0))
        if int(ck.get('budget', 0)):
            raise RuntimeError(f'{name}: the budget features (budget.py) are not in the app')
        self.ddalt_cols = ddalt_cols if ddalt_cols is not None else ck.get('ddalt_cols')     # None = no ddalt block
        self.d = int(ck.get('d', sd['typ'].shape[1])); self.heads = int(heads or ck.get('heads', 6))
        self.layers = int(ck.get('layers', len({k.split('.')[2] for k in sd if k.startswith('tf.layers.')})))
        self.din, self.dc = sd['suit.0.weight'].shape[1], sd['ctx.0.weight'].shape[1]
        self.checks = ck; self.lab = lab
        self.net = build_net(self.din, self.dc, self.d, self.auction, self.heads, self.layers)
        # older runs (v4 no_auction) were trained before h_cond existed; that head then stays untrained and unused
        self.has_cond = 'h_cond.weight' in sd
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        if unexpected or set(missing) - ({'h_cond.weight', 'h_cond.bias'} if not self.has_cond else set()):
            raise RuntimeError(f'{name}: weights do not fit the network (missing {missing}, unexpected {unexpected})')
        self.net.eval()

    # feature blocks in the order of phase3.main; each returns arrays to append to S (per suit) or C (per deal)
    def featurize(self, df):
        if self.view:        # as viewfeat.to_view: hidden cards to LHO, no DD of the real layout
            import viewfeat as VV
            df = df.copy(); df['deal_pbn'] = [VV.view_pbn(p, d) for p, d in zip(df['deal_pbn'].values, df['declarer'].values)]
            df['dd'] = df['need']; df['margin'] = 0; df['leads_beating'] = 0; df['lead_dd'] = None
        S, C = V.encode(df, self.lab)
        AC, AS = V3.encode_auction(df)
        ylead, kill, held, ddl = V3.encode_lead(df, S)
        if self.plan:
            Sx, Cx = V3.plan_features(df); S = np.concatenate([S, Sx], 2); C = np.concatenate([C, Cx], 1)
        if self.cx:
            Sx2, Cx2 = V3.complexity_features(df, ddl, held); S = np.concatenate([S, Sx2], 2); C = np.concatenate([C, Cx2], 1)
        if self.ddalt_cols is not None:
            XA = ddalt_features(df, self.ddalt_cols); C = np.concatenate([C, (XA.values / 3.0).astype(np.float32)], 1)
        if self.lead_mix:
            okl = held & (ddl >= 0); Lx = np.where(okl, (ddl - df['need'].values[:, None]) / 3.0, 0).astype(np.float32)
            S = np.concatenate([S, Lx.reshape(-1, 4, 13)], 2)
        if self.layout:      # after the lead table, as in the patched phase3 (rdd v8 kleurlijn)
            if not os.path.exists(LAYOUT):
                raise FileNotFoundError(f'{self.name} needs {LAYOUT} (the table of suitlayout8.py)')
            import layoutfeat as VL
            S = np.concatenate([S, VL.layout_features(df, LAYOUT, self.lab)], 2)
        if self.sdline:      # deal DD with the single dummy lines, as patch_sdline.py (needs the layout table)
            Ls, Cs, I = sdline_features(df); S = np.concatenate([S, Ls], 2); C = np.concatenate([C, Cs], 1)
        if self.v9:          # lines after the lead, contract lines, defenders' table, as patch_v9.py
            Sv, Cv = v9_features(df, I); S = np.concatenate([S, Sv], 2); C = np.concatenate([C, Cv], 1)
        if self.restr:       # what a normal auction shows about declarer, dummy and the leader's partner (restrfeat.py)
            import restrfeat as VR
            Sr, Cr = VR.restr_features(df); S = np.concatenate([S, Sr], 2); C = np.concatenate([C, Cr], 1)
        if self.cons:        # v10: HCP and length intervals per hand (consfeat.py), from df['cons']; after the v9 block
            import v9feat as VF
            VC = _CF3 if self.grp else _CF
            from .constraints import model_cons          # rich specs (alts, shapes, good, ...) -> boxes, as in training
            if 'cons' in df:
                ext = bool(self.grp)                      # v10.3 reads 12 fields per hand, v10 only hcp and lengths
                df = df.copy(); df['cons'] = [model_cons(c, ext=ext)[0] if c else None for c in df['cons'].values]
            lo, hi, has, self.cons_ignored = VC.boxes_from_specs(df)
            self.cons_ignored = [x for x in self.cons_ignored if x != 'freq']
            from . import bidfreq as BF              # v10.3: expectations weighted by the auction (spec['freq'])
            Sc, Cc = (BF.features(VC, df, lo, hi, has, VF.G_['T'], VF.G_['P']) if self.grp else VC.features(df, lo, hi, has, VF.G_['T'], VF.G_['P'])); S = np.concatenate([S, Sc], 2); C = np.concatenate([C, Cc], 1)
        if self.grp:         # v10.3: field level (level.py: the level of play set in the app, else unknown)
            from . import level as LV
            lv, known = LV.field_input()
            C = np.concatenate([C, np.tile(np.array([[lv / 2.0, known]], np.float32), (len(C), 1))], 1)
        if self.view:        # the opening lead as input (none where df['lead'] is empty)
            L = np.zeros((len(df), 52), np.float32); ok = ylead >= 0; L[np.where(ok)[0], ylead[ok]] = 1
            S = np.concatenate([S, L.reshape(-1, 4, 13)], 2)
        if S.shape[2] != self.din or C.shape[1] != self.dc:
            raise RuntimeError(f'{self.name}: features ({S.shape[2]}, {C.shape[1]}) do not match the weights '
                               f'({self.din}, {self.dc}); check plan/lead_mix/cx/ddalt settings in models.json')
        return S, C, AC, AS, held, ddl

    def calibrate(self, P):
        """P' = softmax(log P / exp(w0) + b) with b = (0, w1..w6); unchanged when there is no recal file."""
        if self.recal is None:
            return P
        z = np.log(np.clip(P, 1e-12, 1)) / np.exp(self.recal[0]) + np.concatenate([[0.0], self.recal[1:]])
        z -= z.max(-1, keepdims=True); e = np.exp(z)
        return (e / e.sum(-1, keepdims=True)).astype(np.float32)

    def run(self, df, batch=2048, raw=False, after=None):
        """Softmax outputs per row: P (n,7) residual classes, lead (n,52) masked to the leader's cards, cond (n,52,7),
        plus held and ddl from the lead table. Unless raw=True, P is recalibrated, and P and cond are adjusted to the level
        of play when one is set (rdd/level.py); the lead head never is.
        after: 'all' or a card index 0-51 averages cond with Vkaart for every lead, or for that lead (middel.py);
        self.mixed says whether that happened. P is averaged with Vkaart 4 too (self.mixed0), except when after is one card."""
        from . import progress
        progress.report('kenmerken en model', None, None)
        S, C, AC, AS, held, ddl = self.featurize(df)
        P, Le, Q = self._forward(S, C, AC, AS, held, batch)
        if raw:
            return P, Le, Q, held, ddl
        from . import level as LV                 # level of play (0-10 per side), off unless set via level.set_level
        P = self.calibrate(P)
        if LV.CURRENT is not None and not self.grp:     # v10.3 takes the level as input (featurize), not afterwards
            need = df['need'].to_numpy(float); sc = df['scoring'].astype(str).to_numpy() if 'scoring' in df else None
            P = LV.adjust(P, df['dd'].to_numpy(float), need, f'a_{self.name}', sc)
            Q = LV.adjust(Q, ddl.astype(float), need[:, None], f'b_{self.name}', None if sc is None else sc[:, None])
        self.mixed = self.mixed0 = False
        from . import middel
        if after is None or after == 'all':              # before the lead; not needed when one lead is asked for
            P, self.mixed0 = middel.before(self, S, C, P, held, ddl, df['dd'].to_numpy(np.float32), df['need'].to_numpy(np.float32))
        if after is not None:

            Q, self.mixed = middel.mix(self, S, C, Q, held, ddl, df['need'].to_numpy(np.float32), None if after == 'all' else int(after))
        return P, Le, Q, held, ddl

    # the context columns of dd_suite.encode that hold the scoring and the vulnerability; nothing else reads them
    _VAR_COLS = slice(7, 10)

    def run_variants(self, df, variants, batch=2048):
        """P (as run returns it) for the same rows under several (vul LIN code, scoring I/P/B) pairs. The features are
        made once; per variant only the scoring and vulnerability columns of the context change. Where that shortcut does
        not hold (a level correction after the model, a view model) or the columns do not match, each variant is run in
        full. Returns a list of P, one per variant."""
        from . import level as LV
        def full():
            out = []
            for v, s in variants:
                d = df.copy(); d['vul'] = v; d['scoring'] = s
                d['scoring_label'] = d['scoring'].map({'I': 'IMPs', 'P': 'matchpoints', 'B': 'board-a-match'}).fillna('other')
                d['decl_vul'] = [V.decl_vul(x, y) for x, y in zip(d['vul'], d['declarer'])]
                out.append(self.run(d, batch)[0])
            return out
        if self.view or (LV.CURRENT is not None and not self.grp):
            return full()
        from . import middel, progress
        progress.report('kenmerken en model', None, None)
        S, C, AC, AS, held, ddl = self.featurize(df)
        def cols(v, s):
            lab = {'I': 'IMPs', 'P': 'matchpoints', 'B': 'board-a-match'}.get(s, 'other')
            dv = np.array([V.decl_vul(v, d) == 'vul' for d in df['declarer'].values], np.float32)
            return np.column_stack([np.full(len(df), lab == 'IMPs', np.float32), np.full(len(df), lab == 'matchpoints', np.float32), dv])
        if not np.array_equal(C[:, self._VAR_COLS], cols(df['vul'].iloc[0], df['scoring'].iloc[0])) or \
                df['vul'].nunique() != 1 or df['scoring'].nunique() != 1:
            return full()
        out = []
        for v, s in variants:
            C2 = C.copy(); C2[:, self._VAR_COLS] = cols(v, s)
            P = self.calibrate(self._forward(S, C2, AC, AS, held, batch)[0])
            out.append(middel.before(self, S, C2, P, held, ddl, df['dd'].to_numpy(np.float32), df['need'].to_numpy(np.float32))[0])
        return out

    def _forward(self, S, C, AC, AS, held, batch=2048):
        import torch, torch.nn.functional as Fn
        P, Le, Q = [], [], []
        with torch.no_grad():
            for b in range(0, len(S), batch):
                sl = slice(b, b + batch)
                xs, xc = torch.from_numpy(np.ascontiguousarray(S[sl])), torch.from_numpy(np.ascontiguousarray(C[sl]))
                if self.auction:
                    out = self.net(xs, xc, torch.from_numpy(AC[sl].astype(np.int64)), torch.from_numpy(AS[sl].astype(np.int64)))
                else:
                    out = self.net(xs, xc)
                res, _, lead_s, _, cond = out
                hb = torch.from_numpy(held[sl])
                P.append(Fn.softmax(res, -1).numpy()); Le.append(Fn.softmax(lead_s.masked_fill(~hb, -1e9), -1).numpy())
                Q.append(Fn.softmax(cond, -1).numpy())
        return np.concatenate(P), np.concatenate(Le), np.concatenate(Q)


class Engine:
    """Loads the labels once and the models on first use. models.json in the weights folder may override file names,
    heads and ddalt_cols per model ('auction' and 'no_auction')."""

    def __init__(self, weights_dir=WEIGHTS):
        self.dir = weights_dir
        self.lab = V.load_labels(LABELS)
        cfg = dict(DEFAULT_MODELS); p = os.path.join(weights_dir, 'models.json')
        if os.path.exists(p):
            cfg.update(json.load(open(p)))
        # every model_<name>.pt with a checks_<name>.json next to it is found by itself, as model '<name>'
        used = {v.get('weights') for v in cfg.values()}
        if os.path.isdir(weights_dir):
            for f in sorted(os.listdir(weights_dir)):
                if not (f.startswith('model_') and f.endswith('.pt')) or f in used: continue
                stem = f[len('model_'):-len('.pt')]; ck = f'checks_{stem}.json'
                if os.path.exists(os.path.join(weights_dir, ck)):
                    cfg.setdefault(stem, {'weights': f, 'checks': ck})
        self.cfg = cfg; self.models = {}

    def available(self):
        return {k: os.path.exists(os.path.join(self.dir, v['weights'])) for k, v in self.cfg.items()}

    ROLES = {'auction': 'standaard met bieding', 'no_auction': 'standaard zonder bieding', 'cons': 'standaard met beperkingen'}
    NAMES = {'v10_3': 'v10.3', 'deep_auction_plan_mix': 'v8 met bieding', 'deep_noauction_plan_mix': 'v8 zonder bieding', 'no_auction': 'v4 zonder bieding'}

    def catalog(self):
        """One entry per model file in the configuration: name, what it reads, whether the file is there, and its role
        as a default. Several keys can point to one file (auction and v9a); 'kind' is the key to ask for it by."""
        out = {}
        for k, v in self.cfg.items():
            f = v.get('weights', ''); stem = os.path.basename(f)[len('model_'):-len('.pt')] if f.startswith(('model_', 'archief/model_')) else f
            e = out.get(f)
            if e is None:
                ck = {}; cp = os.path.join(self.dir, v['checks']) if v.get('checks') else ''
                if cp and os.path.exists(cp):
                    try: ck = json.load(open(cp))
                    except Exception: ck = {}
                reads = 'beperkingen' if int(ck.get('cons', 0)) else 'bieding' if int(ck.get('auction', 0)) else 'geen bieding'
                e = out[f] = dict(kind=k, keys=[], file=f, label=self.NAMES.get(stem, stem), reads=reads, roles=[],
                                  available=os.path.exists(os.path.join(self.dir, f)), archived=f.startswith('archief/'))
            e['keys'].append(k)
            if k in self.ROLES: e['roles'].append(self.ROLES[k])
            if k not in self.ROLES and e['kind'] in self.ROLES: e['kind'] = k       # ask by the model's own name
        return list(out.values())

    def model(self, kind):
        if kind not in self.models:
            c = self.cfg[kind]; w = os.path.join(self.dir, c['weights'])
            if not os.path.exists(w):
                raise FileNotFoundError(f"model '{kind}' not found: put {c['weights']} in {self.dir}")
            self.models[kind] = Model(kind, w, os.path.join(self.dir, c.get('checks', '')), self.lab,
                                      heads=c.get('heads'), ddalt_cols=c.get('ddalt_cols'),
                                      recal=os.path.join(self.dir, c['recal']) if c.get('recal') else None)
        return self.models[kind]
