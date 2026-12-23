"""Penalty doubles and penalty passes inside BEN: small knob shifts, fitted on USBF positions.

docs/notes/doubling_calibration.md has the design and the reasons. BEN rarely doubles a high contract for penalty: X
seldom becomes a search candidate (network score far below the search threshold), and once in the search it carries
hand-tuned handicaps worth 5 to 17 IMPs. This module shifts those two gates, and only in a narrow scope
(robotlab.doubling.scorer.scope):

    'x'   our call when an opponent holds the last bid, X is legal, and it is a suit at the 4-level or higher or NT
          from 3NT up
    'pp'  our call after partner doubled an opponent's suit bid and the next opponent passed (a penalty pass)

How it works, per BotBid.bid in scope: BEN's own bid() runs unchanged and its call stands unless the rule adds a
double (in 'x') or a pass (in 'pp'). The patch never removes or demotes BEN's own X or its own Pass, and never turns
one bid into another. To judge the added call it reuses BEN's own samples and BEN's own rollout and double-dummy
scoring (bidding_rollout, expected_tricks_dd, expected_score) for the calls BEN did not search, on the same deals;
where BEN drew no samples (a single candidate) it samples the way BEN does (sample_hands_for_auction reseeds BEN's
rng from the hand). The decision rule is robotlab.doubling.scorer.decide_ref / decide_naive, the same code the
offline fit uses, with BEN's final ranking re-implemented there.

Knobs (scorer.Knobs; neutral values make the patch an exact no-op, bid() then calls BEN directly):

    ref    x_floor, x_margin, pp_margin    (neutral: None; min_quality, the sample quality the rules trust, None =
                                            BEN's own rule)
    naive  b_x, b_pp                       (neutral: 0)
    both   natural_final                   (scorer.natural_final: 'x' only over an opponent's bid that reads as a
                                            contract to play, never over Blackwood, splinters, cue bids or Texas;
                                            True in both presets, alone it changes nothing)

Presets ``naive_x`` and ``ref_x`` are the naive and ref robots plus this patch with the knob values in
PRESET_KNOBS, the one place to set the fitted values. ben_env writes them, with this patch's version and a digest of
this file and the scorer, into the config text, so they are part of the robot's cfg hash, and ben_env.load installs
the patch for those presets in every BEN process (bid and play workers alike).

Capture mode (``capture=True``, used by robotlab/doubling/capture.py) records every bid() it sees, in scope or not:
the network's output, BEN's candidates and their per-sample scores, BEN's ranked list with its IMP values and
adjustments, sampling quality, the live call, and the per-sample scores of X, Pass and BEN's own top call evaluated
on BEN's samples; the patched call then is BEN's own (unless knobs are also given). ``trace`` receives each record.

Pure Python at import time; BEN's ``botbidder`` module is looked up in sys.modules when ``install`` runs, so this is
tested on the host with a stand-in (tests/test_ben_double_patch.py).
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

from robotlab.doubling import scorer
from robotlab.doubling.scorer import CALLS, Knobs

# Bump when the patch's behaviour changes (it is part of the robot identity with the file digest).
PATCH_VERSION = 2
MODES = ("naive", "ref")
SECTION = "robotlab_doubling"

# preset -> the BEN preset it extends
PRESET_BASE = {"naive_x": "naive", "ref_x": "ref"}

# The knob values of the two presets, from the dev fit and its held_out validation (docs/notes/doubling_calibration.md,
# "Dev fit" and "Held-out validation"; runs/_doubling/fit/ref_held_out/report.txt): ref_x doubles when BEN's own
# samples put X at least 1.5 IMPs above Pass (pp_margin 2.0, the dev choice, failed on held_out); naive_x stays
# neutral (the dev fit found no naive setting). Setting them here changes the presets' config text and so their cfg
# hash. natural_final is on for both presets unless an entry here says otherwise (PRESET_DEFAULTS).
PRESET_KNOBS = {
    "naive_x": {"b_x": 0.0, "b_pp": 0.0, "natural_final": True},
    "ref_x": {"x_floor": None, "x_margin": 1.5, "pp_margin": None, "min_quality": None, "natural_final": True},
}
PRESET_DEFAULTS = {"natural_final": True}

_ACTIVE = None


def log(msg: str) -> None:
    print(f"[doubling] {msg}", file=sys.stderr, flush=True)


# ======================================================================================================================
# presets and identity
# ======================================================================================================================

def mode_of(preset: str) -> str:
    if preset in PRESET_BASE:
        return PRESET_BASE[preset]
    if preset in MODES:
        return preset
    raise ValueError(f"no doubling patch for preset {preset!r}")


def preset_knobs(preset: str) -> Knobs:
    return Knobs.parse({**PRESET_DEFAULTS, **PRESET_KNOBS[preset]}).for_mode(PRESET_BASE[preset])


def digest() -> str:
    """sha1 over this file and the scorer: editing either gives the presets a new identity."""
    h = hashlib.sha1()
    for p in (Path(__file__), Path(scorer.__file__)):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\0")
    return h.hexdigest()[:12]


def config_items(preset: str, knobs: Knobs | None = None) -> list[tuple[str, str]]:
    """The [robotlab_doubling] section of a doubling preset's config text (BEN ignores it; the hash does not)."""
    mode = PRESET_BASE[preset]
    k = (knobs or preset_knobs(preset)).for_mode(mode)
    items = [("mode", mode)]
    for name, v in k.as_dict().items():
        if name == "natural_final" or (mode == "naive") == (name in ("b_x", "b_pp")):
            items.append((name, scorer.value_text(v)))
    items += [("patch_version", str(PATCH_VERSION)), ("patch", digest())]
    return items


# ======================================================================================================================
# the patch
# ======================================================================================================================

def ben_cfg(models, sampler) -> dict:
    """The BEN settings scorer.rank reads, from the loaded models and sampler."""
    out = {}
    for k in scorer.CFG_KEYS:
        src = sampler if k in ("min_sample_hands_auction", "bidding_threshold_sampling") else models
        v = getattr(src, k, None)
        out[k] = v if isinstance(v, (bool, int, float, str, type(None))) else float(v)
    return out


class Patch:
    """The installed patch; ``uninstall()`` restores every BotBid method it replaced."""

    NAMES = ("bid", "get_bid_candidates", "next_bid_np", "sample_hands_for_auction", "translate_hands",
             "bidding_rollout", "expected_score")

    def __init__(self, mode: str, knobs: Knobs | None, modules: dict, *, capture: bool = False, trace=None):
        if mode not in MODES:
            raise ValueError(f"doubling patch mode must be one of {MODES}, not {mode!r}")
        self.mode = mode
        self.knobs = (knobs or Knobs()).for_mode(mode)
        self.m = modules
        self.capture = bool(capture)
        self.trace = trace
        self.errors: list[str] = []
        self.counts = {"calls": 0, "in_scope": 0, "changed": 0, "evaluated": 0, "errors": 0, "not_natural": 0}
        self._saved: list[tuple[object, str, object]] = []
        self.cfg_checked = False

    @property
    def neutral(self) -> bool:
        return self.knobs.neutral(self.mode)

    def _filtered(self, calls, sc) -> bool:
        """An 'x' position outside the natural_final scope: BEN alone, as out of scope."""
        if sc == "x" and self.knobs.natural_final and not scorer.natural_final(calls):
            self.counts["not_natural"] += 1
            return True
        return False

    # --- install / uninstall ------------------------------------------------------------------------------------

    def _set(self, owner, name, new) -> None:
        self._saved.append((owner, name, owner.__dict__[name]))
        setattr(owner, name, new)

    def apply(self) -> "Patch":
        bb = self.m["botbidder"]
        cls = getattr(bb, "BotBid", None)
        missing = [n for n in self.NAMES if cls is None or n not in cls.__dict__]
        for attr in ("bidding", "binary"):
            if not hasattr(bb, attr):
                missing.append(f"botbidder.{attr}")
        if missing:
            raise RuntimeError("BEN lacks the hook points the doubling patch needs (another BEN version?): "
                               + ", ".join(missing))
        for name in self.NAMES:
            self._set(cls, name, getattr(self, f"_wrap_{name}")(cls.__dict__[name]))
        return self

    def uninstall(self) -> None:
        global _ACTIVE
        while self._saved:
            owner, name, old = self._saved.pop()
            setattr(owner, name, old)
        if _ACTIVE is self:
            _ACTIVE = None

    # --- recording wrappers (pass through unless a patched bid() is in progress) --------------------------------

    @staticmethod
    def _st(self_):
        return self_.__dict__.get("_robotlab_dbl")

    def _wrap_get_bid_candidates(self, orig):
        patch = self

        def get_bid_candidates(self_, auction):
            cands, passout = orig(self_, auction)
            st = patch._st(self_)
            if st is not None and st["cands"] is None:
                st["cands"] = [{"bid": c.bid, "insta": None if c.insta_score is None else float(c.insta_score),
                                "who": c.who} for c in cands]
                st["passout"] = bool(passout)
            return cands, passout

        get_bid_candidates.__wrapped__ = orig
        return get_bid_candidates

    def _wrap_next_bid_np(self, orig):
        patch = self

        def next_bid_np(self_, auction):
            out = orig(self_, auction)
            st = patch._st(self_)
            if st is not None and st["nn"] is None:
                st["nn"] = [float(x) for x in out[0]]      # get_bid_candidates zeroes entries of the returned array
            return out

        next_bid_np.__wrapped__ = orig
        return next_bid_np

    def _wrap_sample_hands_for_auction(self, orig):
        patch = self

        def sample_hands_for_auction(self_, auction_so_far, turn_to_bid):
            out = orig(self_, auction_so_far, turn_to_bid)
            st = patch._st(self_)
            if st is not None and st["hands"] is None:
                st["hands"], st["quality"], st["sampled_by"] = out[0], out[4], "ben"
            return out

        sample_hands_for_auction.__wrapped__ = orig
        return sample_hands_for_auction

    def _wrap_translate_hands(self, orig):
        patch = self

        def translate_hands(self_, hands_np, hand_str, n_samples):
            out = orig(self_, hands_np, hand_str, n_samples)
            st = patch._st(self_)
            if st is not None and st["pbn"] is None:
                st["pbn"] = out
            return out

        translate_hands.__wrapped__ = orig
        return translate_hands

    def _wrap_bidding_rollout(self, orig):
        patch = self

        def bidding_rollout(self_, auction_so_far, candidate_bid, hands_np, hands_np_as_pbn):
            st = patch._st(self_)
            if st is not None:
                st["cur"] = candidate_bid
            return orig(self_, auction_so_far, candidate_bid, hands_np, hands_np_as_pbn)

        bidding_rollout.__wrapped__ = orig
        return bidding_rollout

    def _wrap_expected_score(self, orig):
        patch = self

        def expected_score(self_, turn_to_bid, contracts, decl_tricks_softmax):
            out = orig(self_, turn_to_bid, contracts, decl_tricks_softmax)
            st = patch._st(self_)
            if st is not None and st["cur"] is not None:
                # the first score after a candidate's rollout: the double-dummy one (botbidder.py 299-302)
                st["ev"].setdefault(st["cur"], [float(x) for x in out])
                st["cur"] = None
            return out

        expected_score.__wrapped__ = orig
        return expected_score

    # --- the decision -------------------------------------------------------------------------------------------

    def _wrap_bid(self, orig):
        patch = self

        def bid(self_, auction):
            patch.counts["calls"] += 1
            calls = scorer.strip(auction)
            sc = scorer.scope(calls)
            if not patch.capture and (sc is None or patch.neutral or patch._filtered(calls, sc)):
                return orig(self_, auction)                  # exact no-op: BEN alone
            st = {"nn": None, "cands": None, "passout": None, "hands": None, "quality": None, "pbn": None,
                  "cur": None, "ev": {}, "sampled_by": None}
            self_.__dict__["_robotlab_dbl"] = st
            try:
                resp = orig(self_, auction)
            finally:
                self_.__dict__.pop("_robotlab_dbl", None)
                st["cur"] = None
            if sc is not None:
                patch.counts["in_scope"] += 1
            try:
                return patch._after(self_, auction, calls, sc, st, resp)
            except Exception as ex:                          # the patch never costs BEN its own call
                patch.counts["errors"] += 1
                if len(patch.errors) < 20:
                    patch.errors.append(f"{type(ex).__name__}: {ex}")
                    log(f"error after bid {' '.join(calls) or '-'}: {type(ex).__name__}: {ex}; BEN's call kept")
                if os.environ.get("ROBOTLAB_DOUBLING_STRICT"):
                    raise
                return resp

        bid.__wrapped__ = orig
        return bid

    def _record(self, self_, auction, calls, sc, st, resp) -> dict:
        bb = self.m["botbidder"]
        bidding, binary = bb.bidding, bb.binary
        nn = st["nn"]
        if nn is None:
            nn = [float(x) for x in self_.next_bid_np(auction)[0]]
        legal = [i >= 2 and bool(bidding.can_bid(CALLS[i], auction)) for i in range(len(CALLS))]
        who = getattr(resp, "who", None)
        rec = {"mode": self.mode, "calls": calls, "seat": int(self_.seat), "hand": self_.hand_str, "scope": sc,
               "call": resp.bid, "who": who, "rescue": who == "Rescue", "nn": nn, "legal": legal,
               "cands": st["cands"] or [], "passout": st["passout"], "rollout": bool(st["ev"]),
               "ev": dict(st["ev"])}
        if self.mode == "ref":
            ranked = list(getattr(resp, "candidates", None) or [])
            if rec["rescue"] and ranked:
                ranked = ranked[1:]
            if rec["rollout"]:
                rec["ben_ranked"] = [c.bid for c in ranked]
                rec["ben_imp"] = {c.bid: c.expected_imp for c in ranked}
                rec["ben_adj"] = {c.bid: c.adjust for c in ranked}
            contract = bidding.get_contract(auction)
            hands = st["hands"]
            rec["flags"] = {
                "n_samples": 0 if hands is None else int(hands.shape[0]),
                "quality": None if st["quality"] is None else float(st["quality"]),
                "sampled_by": st["sampled_by"],
                "passout": bool(st["passout"]),
                "undisturbed": bool(bidding.undisturbed(auction)),
                "no_bids": int(binary.get_number_of_bids(auction)),
                "level": 0 if contract is None else int(contract[0]),
                "min_score_1": float(self_.get_min_candidate_score(1)),
                "my_bid_no": int(self_.my_bid_no),
                "vul_us": bool(self_.vuln[self_.seat % 2]),
                "vul_them": bool(self_.vuln[(self_.seat + 1) % 2]),
            }
        return rec

    def _evaluate(self, self_, auction, st, rec, wanted) -> None:
        """Per-sample scores of the calls in ``wanted`` on BEN's samples (sampling first if BEN drew none)."""
        todo = [b for b in wanted if b not in rec["ev"] and scorer.legal_mask(rec["calls"])[scorer.BID2ID[b]]]
        if not todo:
            return
        flags = rec["flags"]
        if st["hands"] is None:
            out = self_.sample_hands_for_auction(auction, self_.seat)
            st["hands"], st["quality"], st["sampled_by"] = out[0], out[4], "patch"
            flags.update(n_samples=int(out[0].shape[0]), quality=float(out[4]), sampled_by="patch")
        hands = st["hands"]
        n = int(hands.shape[0])
        if n == 0:
            return
        if st["pbn"] is None:
            st["pbn"] = self_.translate_hands(hands, self_.hand_str, n)
        for b in todo:
            auctions_np = self_.bidding_rollout(auction, b, hands, st["pbn"])
            contracts, tricks = self_.expected_tricks_dd(st["pbn"], auctions_np, b)
            rec["ev"][b] = [float(x) for x in self_.expected_score(len(auction) % 4, contracts, tricks)]
            rec.setdefault("extra", []).append(b)
        self.counts["evaluated"] += 1

    def _after(self, self_, auction, calls, sc, st, resp):
        t0 = time.perf_counter()
        rec = self._record(self_, auction, calls, sc, st, resp)
        if self.mode == "ref":
            cfg = ben_cfg(self_.models, self_.sampler)
            if not self.cfg_checked:
                bad = scorer.check_cfg(cfg)
                if bad:
                    raise RuntimeError("the ref doubling patch does not cover this BEN config: " + "; ".join(bad))
                self.cfg_checked = True
            if self.capture:
                wanted = ["X", "PASS", rec["call"]]
                if not rec["rollout"] and rec["cands"]:
                    wanted.append(rec["cands"][0]["bid"])
                wanted = list(dict.fromkeys(wanted))
            else:
                wanted = sorted(scorer.needed_evs(rec, self.knobs))
            self._evaluate(self_, auction, st, rec, wanted)
            call, rule = scorer.decide_ref(rec, self.knobs, cfg)
        else:
            call, rule = scorer.decide_naive(rec, self.knobs)
        rec["patched"], rec["rule"] = call, rule
        rec["sec_patch"] = round(time.perf_counter() - t0, 3)
        if self.trace is not None:
            self.trace(rec)
        if call != resp.bid:
            self.counts["changed"] += 1
            resp = self._with_call(resp, call, rule, rec)
        return resp

    def _with_call(self, resp, call, rule, rec):
        """BEN's response with our call first: bid, who, and a candidate entry for it."""
        cb = self.m["botbidder"].CandidateBid
        insta = rec["nn"][scorer.BID2ID[call]]
        cand = cb(bid=call, insta_score=insta, alert=False, who=f"doubling:{rule}",
                  explanation=f"doubling patch ({rule})")
        resp.candidates = [cand] + [c for c in (resp.candidates or []) if c.bid != call]
        resp.bid = call
        resp.who = f"doubling:{rule}"
        resp.alert = False
        resp.explanation = cand.explanation
        return resp


# ======================================================================================================================
# entry points
# ======================================================================================================================

def ben_modules() -> dict:
    import importlib
    return {"botbidder": sys.modules.get("botbidder") or importlib.import_module("botbidder")}


def install(mode: str, knobs: Knobs | dict | str | None = None, modules: dict | None = None, *,
            capture: bool = False, trace=None) -> Patch:
    """Install the doubling patch into the BEN imported in this process; returns the Patch (``.uninstall()``)."""
    global _ACTIVE
    if _ACTIVE is not None:
        _ACTIVE.uninstall()
    patch = Patch(mode, Knobs.parse(knobs), modules or ben_modules(), capture=capture, trace=trace).apply()
    _ACTIVE = patch
    return patch


def install_for_preset(preset: str, modules: dict | None = None) -> Patch:
    """The patch of a doubling preset (naive_x, ref_x) with its PRESET_KNOBS values."""
    patch = install(PRESET_BASE[preset], preset_knobs(preset), modules)
    log(f"patch installed for preset {preset} ({patch.knobs.text()}; neutral={patch.neutral})")
    return patch


def for_preset(preset: str, modules: dict | None = None) -> Patch | None:
    """What ben_env.load does per preset: a doubling preset installs its patch; any other preset runs BEN alone,
    so a patch a doubling preset left on the shared BotBid class earlier in this process comes off."""
    if preset in PRESET_BASE:
        return install_for_preset(preset, modules)
    if _ACTIVE is not None:
        _ACTIVE.uninstall()
    return None


def active() -> Patch | None:
    return _ACTIVE
