"""BEN's final bid ranking in Python, the doubling patch's scope, and its decision rule for any knob setting.

One module serves the live patch (robotlab/robots/ben_double_patch.py) and the offline fit, so a knob setting means
the same thing in both. Pure Python plus numpy; nothing here imports BEN.

BEN's ranking (botbidder.py 300-551 at the reference commit, IMP scoring with double dummy as in the ref preset):
every candidate call is bid to the end on the same sampled deals (``bidding_rollout``) and scored per sample
(``expected_score``, our side's score). The candidates are then compared round robin: a candidate's
``expected_imp`` is the IMPs it wins on average, per sample, against every other candidate in the list, rounded to
two decimals (calculate.py ``_round_robin_score``). Adding a candidate therefore moves every other candidate's
value, which is why the capture keeps the per-sample scores and not just the means. To that BEN adds hand-tuned
adjustments (``adjust_terms``), divided by ``factor_to_translate_to_imp``, and sorts on value then rounded network
score; when the samples do not fit the auction (quality below ``bidding_threshold_sampling``) or are too few, it
sorts on the network score first.

The patch acts only in its scope (``scope``): our call when an opponent holds the last bid, X is legal and the
contract is a suit at the 4-level or higher or NT at the 3-level or higher ('x'); and our call after partner doubled
an opponent's suit bid and the next opponent passed ('pp', a penalty pass). It only adds: BEN's own X stays X in
'x', BEN's own Pass stays Pass in 'pp', and otherwise the patched call is BEN's own call or the added X / Pass.

Knobs (``Knobs``), neutral values in brackets:

ref    x_floor [None]    X with a network score of at least this joins the ranking, without the three penalties
                         for a low network score (adjust_min1, adjust_min2, the 'X below 0.1' term)
       x_margin [None]   instead of BEN's X adjustments: X when its IMP edge over Pass on the samples exceeds this,
                         and it also beats BEN's own call when that is a bid
       pp_margin [None]  after partner's double: Pass when its IMP edge over BEN's own call exceeds this
       min_quality [None] the sample quality from which the three rules above trust the samples; None is BEN's
                         own rule (bidding_threshold_sampling, 0.70, and at least min_sample_hands_auction samples).
                         Alone it changes nothing.
naive  b_x [0]           logit bias on X: X when log p(X) + b_x tops every other legal call
       b_pp [0]          logit bias on Pass after partner's double, the same way
both   natural_final [False]  narrows 'x' to opponents' bids that read as a contract to play (``natural_final``):
                         3NT, 6NT and 7NT, and a suit bid that is the bidding side's first bid (a preempt) or a suit
                         that side has bid before. Blackwood, splinters, cue bids, Texas and other artificial 4-level
                         bids then stay with BEN. The fit data hold only final contracts, so they cannot calibrate a
                         double of an artificial bid. On in the naive_x and ref_x presets; alone it changes nothing.

By default the rules respect BEN's own trust rule: where BEN would sort on the network score because the samples fit
the auction badly or are too few, the patch leaves BEN's call alone. In competitive auctions that is most positions
(BEN's quality is often 0.3-0.7 there), so ``min_quality`` lets the fit test a lower bar; the samples stay BEN's.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np

CALLS = ["PAD_START", "PAD_END", "PASS", "X", "XX"] + [f"{lv}{s}" for lv in range(1, 8) for s in "CDHSN"]
BID2ID = {c: i for i, c in enumerate(CALLS)}
PASS_I, X_I, XX_I = 2, 3, 4

# The adjustments a floor-admitted X does without (botbidder.py 359-366 and 476-480).
FLOOR_TERMS = frozenset({"min1", "min2", "x_very_low"})

# BEN settings the ranking reads ([adjustments], [bidding], [sampling] in the config).
CFG_KEYS = ("adjust_min1", "adjust_min2", "adjust_min1_by", "adjust_min2_by", "adjust_NN", "adjust_NN_undisturbed",
            "adjust_NN_Few_Samples", "adjust_X", "adjust_XX", "adjust_passout", "adjust_passout_negative",
            "use_adjustment", "factor_to_translate_to_imp", "use_biddingquality", "min_sample_hands_auction",
            "bidding_threshold_sampling", "matchpoint", "use_real_imp_or_mp_bidding", "double_dummy_calculator",
            "consult_bba", "estimator")


# ======================================================================================================================
# knobs
# ======================================================================================================================

@dataclass(frozen=True)
class Knobs:
    x_floor: float | None = None
    x_margin: float | None = None
    pp_margin: float | None = None
    min_quality: float | None = None
    b_x: float = 0.0
    b_pp: float = 0.0
    natural_final: bool = False

    def __post_init__(self):
        for f in ("x_floor", "x_margin", "pp_margin"):
            v = getattr(self, f)
            if v is not None and not math.isfinite(float(v)):
                raise ValueError(f"{f} must be a finite number or None, not {v!r}")
        if self.x_floor is not None and self.x_floor < 0:
            raise ValueError("x_floor must be >= 0")
        if self.min_quality is not None and not -1 <= float(self.min_quality) <= 1:
            raise ValueError("min_quality must lie in [-1, 1] (BEN's quality scale)")
        for f in ("b_x", "b_pp"):
            v = float(getattr(self, f))
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{f} must be a finite number >= 0 (the patch only adds doubles), not {v!r}")

    def neutral(self, mode: str) -> bool:
        if mode == "naive":
            return self.b_x == 0 and self.b_pp == 0
        if mode == "ref":
            return self.x_floor is None and self.x_margin is None and self.pp_margin is None
        raise ValueError(f"mode must be naive or ref, not {mode!r}")

    def for_mode(self, mode: str) -> "Knobs":
        """Only the knobs the mode reads (the others neutral): what enters the config hash."""
        nf = bool(self.natural_final)
        if mode == "naive":
            return Knobs(b_x=float(self.b_x), b_pp=float(self.b_pp), natural_final=nf)
        if mode == "ref":
            f = lambda v: None if v is None else float(v)  # noqa: E731
            return Knobs(x_floor=f(self.x_floor), x_margin=f(self.x_margin), pp_margin=f(self.pp_margin),
                         min_quality=f(self.min_quality), natural_final=nf)
        raise ValueError(f"mode must be naive or ref, not {mode!r}")

    def as_dict(self) -> dict:
        return asdict(self)

    def text(self) -> str:
        """Canonical 'x_floor=none,x_margin=2.0,...,natural_final=false' (config text, file names, logs)."""
        return ",".join(f"{f.name}={value_text(getattr(self, f.name))}" for f in fields(self))

    @classmethod
    def parse(cls, text: str | dict | None) -> "Knobs":
        """'x_floor=0.001,x_margin=2' or a dict; 'none' means None (neutral)."""
        if text is None or text == "" or text == "neutral":
            return cls()
        if isinstance(text, Knobs):
            return text
        items = text.items() if isinstance(text, dict) else (p.split("=", 1) for p in str(text).split(",") if p.strip())
        names = {f.name for f in fields(cls)}
        kw = {}
        for k, v in items:
            k = str(k).strip()
            if k not in names:
                raise ValueError(f"unknown knob {k!r} (knobs: {', '.join(sorted(names))})")
            if k == "natural_final":
                t = str(v).strip().lower()
                if t not in ("true", "false", "1", "0", "1.0", "0.0", "yes", "no"):
                    raise ValueError(f"natural_final must be true or false, not {v!r}")
                kw[k] = t in ("true", "1", "1.0", "yes")
            elif v is None or str(v).strip().lower() in ("none", "null", ""):
                if k in ("b_x", "b_pp"):
                    raise ValueError(f"{k} cannot be none")
                kw[k] = None
            else:
                kw[k] = float(v)
        return cls(**kw)


def value_text(v) -> str:
    """A knob value as the config text and Knobs.text write it: none, true / false, or repr(float)."""
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "true" if v else "false"
    return repr(float(v))


# ======================================================================================================================
# auctions and scope (calls in BEN's spelling, PAD_START / PAD_END ignored)
# ======================================================================================================================

def strip(auction) -> list[str]:
    return [c for c in auction if c not in ("PAD_START", "PAD_END")]


def last_bid(calls) -> tuple[int | None, str | None]:
    for j in range(len(calls) - 1, -1, -1):
        if calls[j] not in ("PASS", "X", "XX"):
            return j, calls[j]
    return None, None


def x_scope(calls) -> bool:
    """An opponent holds the last bid, X is legal, and it is a suit at the 4-level or higher or NT from 3NT up."""
    calls = strip(calls)
    j, bid = last_bid(calls)
    if bid is None or (len(calls) - j) % 2 == 0:
        return False
    if any(c != "PASS" for c in calls[j + 1:]):
        return False
    level, strain = int(bid[0]), bid[1]
    return level >= 3 if strain == "N" else level >= 4


def pp_scope(calls) -> bool:
    """Partner doubled an opponent's suit bid (the last bid) and the next opponent passed."""
    calls = strip(calls)
    n = len(calls)
    if n < 3 or calls[-1] != "PASS" or calls[-2] != "X":
        return False
    j, bid = last_bid(calls)
    if bid is None or bid[1] == "N":
        return False
    return all(c == "PASS" for c in calls[j + 1:n - 2])


def natural_final(calls) -> bool:
    """Whether the last bid (an opponent's, in 'x' scope) reads as a contract to play.

    NT: 3NT, 6NT and 7NT only. A suit bid: natural when its side has bid that suit before (by either partner: a raise
    or a rebid); not when the other side bid the suit first (a cue bid, such as 2H-4H as a leaping Michaels);
    natural when it is the side's first bid (an opening, overcall or jump preempt; earlier doubles are not bids), or
    when the side showed its suits with an earlier cue bid of the other side's suit (2H P P 3H P 4S: the choice
    after Michaels) or with a double (2H P 3H X P 4C P 4S: the doubler's own suit). Everything else at the 4-level and up (4NT and 5NT, a new suit after the side has bid:
    splinters, cue bids, Texas, Gerber, Blackwood replies) is treated as possibly artificial."""
    calls = strip(calls)
    j, bid = last_bid(calls)
    if bid is None:
        return False
    level, strain = int(bid[0]), bid[1]
    if strain == "N":
        return level in (3, 6, 7)
    ours, theirs, doubled = [], set(), False
    for i in range(j):
        c = calls[i]
        if c == "X" and (j - i) % 2 == 0:
            doubled = True
        if c in ("PASS", "X", "XX"):
            continue
        if (j - i) % 2 == 0:
            ours.append((c, c[1] in theirs and c[1] != "N" and not any(o[0][1] == c[1] for o in ours)))
        else:
            theirs.add(c[1])
    if any(c[1] == strain for c, _ in ours):
        return True
    if strain in theirs:
        return False
    return not ours or doubled or any(cue for _, cue in ours)


def scope(calls) -> str | None:
    if x_scope(calls):
        return "x"
    if pp_scope(calls):
        return "pp"
    return None


def legal_mask(calls) -> list[bool]:
    """Which of BEN's 40 calls the next player may make (BEN's bidding.can_bid on a finished-free auction)."""
    calls = strip(calls)
    n = len(calls)
    j, bid = last_bid(calls)
    out = [False] * len(CALLS)
    out[PASS_I] = True
    if bid is not None:
        tail = [c for c in calls[j + 1:] if c != "PASS"]
        opp = (n - j) % 2 == 1
        out[X_I] = opp and not tail
        out[XX_I] = (not opp) and tail == ["X"]
    floor = -1 if bid is None else BID2ID[bid]
    for i in range(5, len(CALLS)):
        out[i] = i > floor
    return out


# ======================================================================================================================
# BEN's arithmetic (scoring.diff_to_imps, calculate._round_robin_score)
# ======================================================================================================================

_IMP_TOP = (10, 40, 80, 120, 160, 210, 260, 310, 360, 420, 490, 590, 740, 890, 1090, 1290, 1490, 1740, 1990, 2240,
            2490, 2990, 3490, 3990)


def diff_to_imps(diff) -> int:
    """scoring.diff_to_imps: unsigned IMPs of a score difference (<= 10 is 0, <= 40 is 1, ...)."""
    a = abs(diff)
    for i, top in enumerate(_IMP_TOP):
        if a <= top:
            return i
    return 24


def imp_value(diff) -> int:
    imps = diff_to_imps(diff)
    return imps if diff >= 0 else -imps


def round_robin_imp(evs: dict) -> dict:
    """calculate.calculate_imp_score: per candidate, IMPs won per sample against every other candidate, averaged and
    rounded to two decimals. ``evs`` maps call -> per-sample scores, aligned by sample, in BEN's candidate order."""
    keys = list(evs)
    n = len(keys)
    if n == 0:
        return {}
    if n == 1:
        return {keys[0]: round(0.0, 2)}
    num = len(evs[keys[0]])
    for k in keys:
        if len(evs[k]) != num:
            raise ValueError(f"per-sample scores of {k} have {len(evs[k])} samples, expected {num}")
    w = [1.0] * num
    total = sum(w)
    if total <= 0:
        return {k: 0.0 for k in keys}
    cols = {k: [float(v) for v in evs[k]] for k in keys}
    norm = total * (n - 1)
    out = {}
    for i in range(n):
        di = cols[keys[i]]
        acc = 0.0
        for j in range(n):
            if i == j:
                continue
            dj = cols[keys[j]]
            for s in range(num):
                acc += imp_value(di[s] - dj[s]) * w[s]
        out[keys[i]] = round(acc / norm, 2)
    return out


def edge(ev_a, ev_b) -> float:
    """Mean IMPs per sample of call a against call b (a's round-robin value with only b in the list, unrounded)."""
    if len(ev_a) != len(ev_b):
        raise ValueError("per-sample scores not aligned")
    if not len(ev_a):
        return 0.0
    return sum(imp_value(float(a) - float(b)) for a, b in zip(ev_a, ev_b)) / len(ev_a)


def mean_score(ev) -> float:
    """np.mean of BEN's float64 per-sample scores (pairwise summation, as BEN computes expected_score)."""
    return float(np.mean(np.asarray(ev, dtype=np.float64)))


# ======================================================================================================================
# BEN's adjustments and ranking
# ======================================================================================================================

def adjust_terms(bid: str, insta: float, flags: dict, cfg: dict, expected_score: float) -> list[tuple[str, float]]:
    """BEN's adjustment terms for one candidate, raw (score points), in the order botbidder.py adds them.

    flags: n_samples, undisturbed, passout, min_score_1 (get_min_candidate_score(1)), no_bids, level (current
    contract level, 0 if none), vul_us, vul_them. The 'penalty meaning' X terms need EPBot (consult_bba) and are
    not reproduced; ``check_cfg`` refuses such a config."""
    t: list[tuple[str, float]] = []
    if insta < cfg["adjust_min1"]:
        t.append(("min1", -cfg["adjust_min1_by"]))
    if insta < cfg["adjust_min2"]:
        t.append(("min2", -cfg["adjust_min2_by"]))
    if bid[0] not in ("5", "6", "7"):
        if flags["n_samples"] <= cfg["min_sample_hands_auction"]:
            t.append(("nn_few", cfg["adjust_NN_Few_Samples"] * insta))
        elif flags["undisturbed"]:
            t.append(("nn_undisturbed", cfg["adjust_NN_undisturbed"] * insta))
        else:
            t.append(("nn", cfg["adjust_NN"] * insta))
    ax = cfg["adjust_X"]
    if flags["passout"] and insta < flags["min_score_1"]:
        if BID2ID[bid] > 4:
            if expected_score < 0:
                t.append(("passout_bid", expected_score * cfg["adjust_passout_negative"]))
            else:
                t.append(("passout_bid", cfg["adjust_passout"]))
        if bid == "X":
            low = expected_score < (200 if flags["vul_them"] else 100)
            t.append(("passout_x", -2 * ax if low else -ax))
        if bid == "XX":
            t.append(("passout_xx", -2 * cfg["adjust_XX"] if flags["vul_us"] else -cfg["adjust_XX"]))
    elif bid == "X" and insta < 0.5 and flags["no_bids"] > 4:
        t.append(("x_general", -2 * ax if flags["level"] > 5 else -ax))
    if bid == "X" and insta < 0.1:
        t.append(("x_very_low", -2 * ax))
    return t


def total(terms) -> float:
    a = 0
    for _, v in terms:
        a = a + v
    return a


def trust_simulation(flags: dict, cfg: dict) -> bool:
    """BEN sorts on the simulation unless the samples fit the auction badly or are too few (botbidder.py 524-533)."""
    if cfg["use_biddingquality"]:
        if flags["quality"] is None or flags["quality"] < cfg["bidding_threshold_sampling"]:
            return False
        if flags["n_samples"] < cfg["min_sample_hands_auction"]:
            return False
    return True


def patch_trust(flags: dict, cfg: dict, knobs: "Knobs") -> bool:
    """Whether the patch's rules may use the samples: BEN's own rule, or with ``min_quality`` that quality and
    at least min_sample_hands_auction samples."""
    if knobs.min_quality is None:
        return trust_simulation(flags, cfg)
    q = flags.get("quality")
    return q is not None and q >= knobs.min_quality and flags["n_samples"] >= cfg["min_sample_hands_auction"]


def rank(cands, evs: dict, flags: dict, cfg: dict, floor=(), trust: bool | None = None) -> list[dict]:
    """BEN's final order of ``cands`` ([{'bid', 'insta'}] in BEN's candidate order) given the per-sample scores.

    Returns one dict per candidate, best first: bid, insta, imp (round-robin value), adj (adjustment in IMPs), value
    (imp + adj), terms. ``floor``: calls that keep their candidate place without the low-network-score penalties
    (FLOOR_TERMS). ``trust``: sort on the simulation (True) or the network (False); None is BEN's rule."""
    order = [c["bid"] for c in cands]
    imp = round_robin_imp({b: evs[b] for b in order})
    rows = []
    for c in cands:
        b, insta = c["bid"], float(c["insta"])
        terms = adjust_terms(b, insta, flags, cfg, mean_score(evs[b]))
        if b in floor:
            terms = [t for t in terms if t[0] not in FLOOR_TERMS]
        raw = total(terms) if cfg["use_adjustment"] else 0
        adj = float(raw) / cfg["factor_to_translate_to_imp"]
        rows.append({"bid": b, "insta": insta, "imp": float(imp[b]), "adj": adj, "value": float(imp[b]) + adj,
                     "terms": terms})
    if trust_simulation(flags, cfg) if trust is None else trust:
        key = lambda r: (r["imp"] + r["adj"], round(r["insta"], 2))  # noqa: E731
    else:
        key = lambda r: (r["insta"], r["imp"] + r["adj"])  # noqa: E731
    return sorted(rows, key=key, reverse=True)


def check_cfg(cfg: dict) -> list[str]:
    """What in a BEN config the ref re-implementation does not cover (empty: covered)."""
    bad = []
    if cfg.get("matchpoint"):
        bad.append("matchpoint scoring")
    if not cfg.get("use_real_imp_or_mp_bidding") or not cfg.get("double_dummy_calculator"):
        bad.append("ranking without real IMPs on double dummy")
    if cfg.get("consult_bba"):
        bad.append("EPBot consulted (X meaning adjustments, BBA candidates)")
    if cfg.get("estimator") not in (None, "none"):
        bad.append(f"estimator {cfg.get('estimator')!r}")
    return bad


# ======================================================================================================================
# BEN's own call from a capture record, and the patched call
# ======================================================================================================================

def ben_call(rec: dict, cfg: dict) -> tuple[str, str]:
    """BEN's (unpatched) call re-computed from a ref capture record: (call, how). how is 'ranking' (the candidates
    re-ranked from their per-sample scores), 'nn' (BEN ran no search: its first candidate), 'rescue' (BEN's ranked
    top was Pass and its rescue rule, which samples partner's hand with the contract network, bid instead: that bid
    comes from the record), or 'record' (no candidates recorded)."""
    cands = rec.get("cands") or []
    if not cands:
        return rec["call"], "record"
    if rec.get("rollout"):
        top, how = rank(cands, rec["ev"], rec["flags"], cfg)[0]["bid"], "ranking"
    else:
        top, how = cands[0]["bid"], "nn"
    if top == "PASS" and rec.get("rescue"):
        return rec["call"], "rescue"
    return top, how


def naive_call(rec: dict) -> str:
    """Naive BEN's call: the legal call with the highest network score (first on ties, as np.argmax)."""
    nn = np.asarray(rec["nn"], dtype=np.float32)
    v = np.where(np.asarray(rec["legal"], dtype=bool), nn, np.float32(-1.0))
    return CALLS[int(np.argmax(v))]


def needed_evs(rec: dict, knobs: Knobs) -> set[str]:
    """The calls whose per-sample scores the ref rule needs for this record (beyond BEN's own)."""
    c, sc = rec["call"], rec["scope"]
    need: set[str] = set()
    if filtered(rec, knobs):
        return need
    if sc == "x" and c != "X" and rec["legal"][X_I]:
        nn_x = float(rec["nn"][X_I])
        in_ben = any(x["bid"] == "X" for x in rec.get("cands") or [])
        if not ((knobs.x_floor is not None and nn_x >= knobs.x_floor) or in_ben):
            return need
        if knobs.x_margin is not None:
            need |= {"X", "PASS", c}
        elif knobs.x_floor is not None:
            need |= {"X"} | {x["bid"] for x in base_cands(rec)}
    elif sc == "pp" and c != "PASS" and knobs.pp_margin is not None:
        need |= {"PASS", c}
    return need


def base_cands(rec: dict) -> list[dict]:
    """BEN's ranked candidate list, or when BEN ran no search its first candidate alone."""
    cands = rec.get("cands") or []
    return list(cands) if rec.get("rollout") else cands[:1]


def filtered(rec: dict, knobs: Knobs) -> bool:
    """An 'x' position the natural_final filter takes out of scope."""
    return rec.get("scope") == "x" and bool(knobs.natural_final) and not natural_final(rec["calls"])


def decide_ref(rec: dict, knobs: Knobs, cfg: dict, call: str | None = None) -> tuple[str, str]:
    """The patched ref call: (call, rule). ``call`` is BEN's own call (default the record's live call)."""
    c = rec["call"] if call is None else call
    sc = rec.get("scope")
    if sc is None or knobs.neutral("ref"):
        return c, "ben"
    if filtered(rec, knobs):
        return c, "not_natural"
    ev, flags = rec.get("ev") or {}, rec.get("flags") or {}
    if sc == "x":
        if c == "X" or not rec["legal"][X_I]:
            return c, "ben"
        nn_x = float(rec["nn"][X_I])
        floor = knobs.x_floor is not None and nn_x >= knobs.x_floor
        in_ben = any(x["bid"] == "X" for x in rec.get("cands") or [])
        if not (floor or in_ben) or (knobs.x_floor is None and knobs.x_margin is None):
            return c, "ben"
        if not flags.get("n_samples"):
            return c, "no_samples"
        if not patch_trust(flags, cfg, knobs):
            return c, "untrusted"
        if knobs.x_margin is not None:
            _need(ev, ("X", "PASS", c))
            ok = edge(ev["X"], ev["PASS"]) > knobs.x_margin and (c == "PASS" or edge(ev["X"], ev[c]) > 0)
            return ("X", "x_margin") if ok else (c, "ben")
        base = base_cands(rec)
        if not any(x["bid"] == "X" for x in base):
            base = base + [{"bid": "X", "insta": nn_x}]
        _need(ev, [x["bid"] for x in base])
        top = rank(base, ev, flags, cfg, floor=("X",) if floor else (), trust=True)[0]["bid"]
        return ("X", "x_floor") if top == "X" else (c, "ben")
    if sc == "pp":
        if c == "PASS" or knobs.pp_margin is None:
            return c, "ben"
        if not flags.get("n_samples"):
            return c, "no_samples"
        if not patch_trust(flags, cfg, knobs):
            return c, "untrusted"
        _need(ev, ("PASS", c))
        return ("PASS", "pp_margin") if edge(ev["PASS"], ev[c]) > knobs.pp_margin else (c, "ben")
    return c, "ben"


def decide_naive(rec: dict, knobs: Knobs, call: str | None = None) -> tuple[str, str]:
    """The patched naive call: X (Pass after partner's double) when its biased log network score tops every other
    legal call, else BEN's own call."""
    c = rec["call"] if call is None else call
    sc = rec.get("scope")
    if sc is None or knobs.neutral("naive"):
        return c, "ben"
    if filtered(rec, knobs):
        return c, "not_natural"
    target, b = (X_I, knobs.b_x) if sc == "x" else (PASS_I, knobs.b_pp)
    if c == CALLS[target] or b == 0 or not rec["legal"][target]:
        return c, "ben"
    with np.errstate(divide="ignore"):
        v = np.log(np.asarray(rec["nn"], dtype=np.float64))
    v[target] += b
    v = np.where(np.asarray(rec["legal"], dtype=bool), v, -np.inf)
    if int(np.argmax(v)) == target:
        return CALLS[target], "b_x" if target == X_I else "b_pp"
    return c, "ben"


def decide(rec: dict, knobs: Knobs, cfg: dict | None = None, mode: str | None = None,
           call: str | None = None) -> tuple[str, str]:
    mode = mode or rec.get("mode")
    if mode == "naive":
        return decide_naive(rec, knobs, call)
    return decide_ref(rec, knobs, cfg, call)


class MissingScores(KeyError):
    """The record lacks the per-sample scores of a call the rule needs (not captured)."""


def _need(ev: dict, calls) -> None:
    missing = [c for c in calls if c not in ev]
    if missing:
        raise MissingScores(f"no per-sample scores for {', '.join(missing)}")
