"""Card-play worker (BEN venv): auction + opening lead -> robots play k tricks -> every card logged.

    python -m robotlab.robots.play_worker --job job.json --out out.jsonl --worker k --workers K
                                          [--limit n] [--max-new m]

The auction is fixed by the job, completed by robots after a prefix (with the same filters
as the bidding worker), or read per deal from bid-worker output (bidding studies scored with
robot play). For each candidate lead, BEN plays all four seats for k complete tricks
(k = 13: the whole hand); DD finishes the play host-side. Every card is logged as
[seat, card, reason]: our carding's reason code when the carding patch chose the card,
'ben:<who>' when BEN did, 'fixed' for a lead set by the job. With constraints, each row also
carries 'constraints_stats' (the constraints patch's sampler summary for that row; a robot
auction's sampling is added to the first row of its deal).

One row per (deal, branch, lead), flushed per row; every row of a deal carries 'of' (rows
the deal produces) so a restart can tell finished deals from interrupted ones. Exit codes
as the bidding worker: 0 done, 3 recycled after --max-new deals, 2 bad job, 1 error.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import traceback
import types
from dataclasses import dataclass, field

from robotlab.robots import ben_env, hooks
from robotlab.robots.ben_env import SEATS, card_code, card_name, seat_index
from robotlab.robots.bid_worker import (
    EXIT_DONE, EXIT_ERROR, EXIT_JOB, EXIT_RECYCLE, JobError, RowWriter, _filters, auction_over,
    ben_robot, cell_setting, complete_auction, contract, deal_seed, fill, job_path, legal, load_deals,
    load_job, log, next_seat, norm_call, over_memory, parse_args, parse_vul, read_rows, robot_config,
    StopCheck, constraints_stats, merge_constraints_stats, row_stats, shard, start_watchdog,
)

# leads: a list of cards, or one of these
#   robot   BEN chooses the lead (bidding studies scored with robot play)
#   all     one lead per suit the leader holds, the card our lead agreements choose
#           (carding.leads.lead_card), plus the cards in 'lead_extra'; 'agreed' is the
#           same (the pipeline's name for it)
#   runs    one lead per run of touching cards (the top card): every DD-distinct lead
LEAD_MODES = ("robot", "all", "agreed", "runs")


# --------------------------------------------------------------------------
# plan of a cell
# --------------------------------------------------------------------------

@dataclass
class PlayPlan:
    dealer: int
    vul: tuple
    fixed: list | None             # a complete auction, or None
    prefix: list                   # robot-completed auction: our prefix ...
    filters: list                  # ... and the robot decisions it must contain
    leads: object                  # [card codes] | 'all' | 'agreed' | 'runs' | 'robot'
    leader: int | None             # expected opening leader (checked per deal)
    declarer: int | None           # expected declarer (checked per deal)
    k: int
    carding_seats: frozenset | None  # None = the two defenders
    values: dict = field(default_factory=dict)
    lead_extra: list = field(default_factory=list)   # card codes added to 'all' / 'agreed'


def play_plan(job: dict, cell: dict) -> PlayPlan:
    values = dict(cell.get("values") or {})
    dealer = seat_index(cell_setting(job, cell, "dealer", "N"))
    vul = parse_vul(cell_setting(job, cell, "vul", [False, False]))
    auc = fill(cell_setting(job, cell, "auction", {}) or {}, values)
    if isinstance(auc, list):
        auc = {"fixed": auc}
    fixed = prefix = None
    filters = []
    if "fixed" in auc:
        fixed = [norm_call(c) for c in auc["fixed"]]
        b = []
        for c in fixed:
            if not legal(c, b):
                raise JobError(f"illegal call {c} after {' '.join(b) or '-'} in the fixed auction")
            b.append(c)
        if not auction_over(fixed):
            raise JobError(f"fixed auction is not complete: {' '.join(fixed)}")
    else:
        prefix = [norm_call(c) for c in auc.get("prefix", [])]
        filters = _filters(auc.get("filters"), values)
        b = list(prefix)
        for seat, _ in filters:
            if next_seat(dealer, b) != seat:
                raise JobError(f"filter for {SEATS[seat]} is not the next call after {' '.join(b) or '-'}")
            b.append("PASS")
    leads = fill(cell_setting(job, cell, "leads", "robot"), values)
    if isinstance(leads, str) and leads not in LEAD_MODES:
        leads = [x for x in leads.replace(",", " ").split() if x]
    if isinstance(leads, list):
        try:
            leads = [card_code(x) for x in leads]
        except ValueError as ex:
            raise JobError(str(ex)) from ex
        if not leads:
            raise JobError("an empty lead list")
    extra = fill(cell_setting(job, cell, "lead_extra", []) or [], values)
    if isinstance(extra, str):
        extra = [x for x in extra.replace(",", " ").split() if x]
    try:
        extra = [card_code(x) for x in extra]
    except ValueError as ex:
        raise JobError(f"lead_extra: {ex}") from ex
    k = int(cell_setting(job, cell, "k", 3))
    if not 0 <= k <= 13:
        raise JobError(f"k must be 0..13, not {k}")
    leader = cell_setting(job, cell, "leader")
    declarer = cell_setting(job, cell, "declarer")
    seats = cell_setting(job, cell, "carding_seats")
    return PlayPlan(dealer, vul, fixed, prefix or [], filters, leads,
                    seat_index(leader) if leader is not None else None,
                    seat_index(declarer) if declarer is not None else None, k,
                    frozenset(seat_index(s) for s in seats) if seats else None, values, extra)


# --------------------------------------------------------------------------
# what to play on a deal
# --------------------------------------------------------------------------

@dataclass
class Item:
    branch: str | None
    calls: list | None
    reason: str | None = None      # None = playable
    filters: list = field(default_factory=list)


def robot_completed(dealer: int, prefix, filters, robot):
    """(auction, filter calls, ok): our prefix, the filtered robot calls, robots to the end."""
    auction, calls = list(prefix), []
    for seat, allowed in filters:
        call = norm_call(robot(seat, auction))
        if not legal(call, auction):
            raise RuntimeError(f"robot {SEATS[seat]} made illegal call {call}")
        calls.append(call)
        auction.append(call)
        if call not in allowed or auction_over(auction):
            return auction, calls, False
    return complete_auction(dealer, auction, robot), calls, True


def deal_items(plan: PlayPlan, bid_row=None, robot=None, branches=None) -> list[Item]:
    """Auctions to play on one deal: per branch of a bid row, the fixed one, or a robot one."""
    if bid_row is not None:
        if not bid_row.get("ok"):
            return [Item(None, None, bid_row.get("error") and "error" or "filter",
                         list(bid_row.get("filters") or []))]
        out = []
        for key, calls in (bid_row.get("branches") or {}).items():
            if branches and key not in branches:
                continue
            out.append(Item(key, list(calls), None) if calls else Item(key, None, "illegal"))
        return out
    if plan.fixed is not None:
        return [Item(None, list(plan.fixed))]
    auction, calls, ok = robot_completed(plan.dealer, plan.prefix, plan.filters, robot())
    return [Item(None, auction, None if ok else "filter", calls)]


def lead_groups(hand) -> list[list[int]]:
    """The leader's cards split into runs of touching ranks per suit. At trick 1 touching
    cards are double-dummy equivalent, so one lead per run covers every distinct lead."""
    groups = []
    for c in sorted(int(x) for x in hand):
        if groups and c == groups[-1][-1] + 1 and c // 13 == groups[-1][-1] // 13:
            groups[-1].append(c)
        else:
            groups.append([c])
    return groups


def agreed_leads(leader_hand, strain: str) -> list[int]:
    """One lead per suit the leader holds: the card our lead agreements choose in it
    (carding.leads.lead_card, standard library only), suits in S H D C order."""
    from robotlab.carding.leads import lead_card
    held = sorted(int(x) for x in leader_hand)
    return [int(lead_card(held, "NT" if strain == "N" else strain, suit=s)[0])
            for s in range(4) if any(c // 13 == s for c in held)]


def leads_for(plan: PlayPlan, leader_hand, strain: str = "N") -> list[tuple]:
    """[(lead code or None for the robot's choice, group or None, reject reason or None)]."""
    held = {int(x) for x in leader_hand}
    if plan.leads == "robot":
        return [(None, None, None)]
    if plan.leads == "runs":
        return [(g[0], g, None) for g in lead_groups(leader_hand)]
    if plan.leads in ("all", "agreed"):
        out = [(c, None, None) for c in agreed_leads(leader_hand, strain)]
        seen = {c for c, _, _ in out}
        for c in plan.lead_extra:
            if c not in seen:
                seen.add(c)
                out.append((c, None, None if c in held else "lead_not_held"))
        return out
    return [(c, None, None if c in held else "lead_not_held") for c in plan.leads]


def lead_key(plan: PlayPlan, code) -> str:
    return "robot" if plan.leads == "robot" else card_name(code)


def row_key(row: dict) -> tuple:
    return row.get("i"), row.get("branch"), row.get("lead_key", row.get("lead"))


# --------------------------------------------------------------------------
# tricks
# --------------------------------------------------------------------------

def trick_winner(trick, trump: int | None) -> int:
    """Seat winning a complete trick [(seat, card), ...] (trump: suit index or None)."""
    led = trick[0][1] // 13

    def power(sc):
        suit, rank = sc[1] // 13, sc[1] % 13
        if trump is not None and suit == trump:
            return 2, -rank
        return (1, -rank) if suit == led else (0, 0)

    return max(trick, key=power)[0]


def trick_winners(cards, strain: str) -> list[int]:
    trump = None if strain == "N" else "SHDC".index(strain)
    return [trick_winner([(s, c) for s, c, *_ in cards[t:t + 4]], trump)
            for t in range(0, len(cards) - len(cards) % 4, 4)]


# --------------------------------------------------------------------------
# BEN-backed play
# --------------------------------------------------------------------------

class _Stop(Exception):
    """Raised from the channel after k tricks: the cheapest way out of Driver.play."""


class CardLog:
    """BEN's channel. Driver.play sends a 'card_played' message for every card but the
    opening lead; we record each with its reason and stop after k complete tricks."""

    def __init__(self, k: int, context: hooks.PlayContext, who=lambda: None, t0: float | None = None):
        self.limit = 4 * k
        self.context = context
        self.who = who
        self.cards: list[tuple[int, int, str]] = []
        self.t0 = time.time() if t0 is None else t0
        self.sec_tricks: list[float] = []   # cumulative seconds after each complete trick

    def add(self, seat: int, card: int, reason: str) -> None:
        self.cards.append((seat, card, reason))
        self.context.record(seat, card, reason)
        if len(self.cards) % 4 == 0:
            self.sec_tricks.append(round(time.time() - self.t0, 3))
        if len(self.cards) >= self.limit:
            raise _Stop()

    async def send(self, message: str) -> None:
        m = json.loads(message)
        if m.get("message") != "card_played":
            return
        seat, card = int(m["player"]), card_code(m["card"])
        reason = self.context.take_reason(seat, card)
        if reason is None:
            # trick 13 is played without a CardResp from the robot
            reason = "ben:last" if len(self.cards) >= 48 else hooks.ben_reason(self.who())
        self.add(seat, card, reason)


class _FastAsyncio(types.ModuleType):
    """asyncio for game.py with a no-op sleep: Driver.play sleeps 2 x 10 ms per card so a
    GUI can redraw, about 1 s per board for nothing."""

    def __init__(self):
        super().__init__("asyncio")

    def __getattr__(self, name):
        return getattr(asyncio, name)

    @staticmethod
    async def sleep(delay, result=None):
        return result


class BenPlayer:
    """Plays one (deal, auction, lead) with four BEN robots."""

    def __init__(self, ben, context: hooks.PlayContext | None = None, fast: bool = True):
        self.ben = ben
        self.ctx = hooks.CONTEXT if context is None else context
        self.sec_tricks: list[float] = []
        if fast and not isinstance(ben.game.asyncio, _FastAsyncio):
            ben.game.asyncio = _FastAsyncio()

    def robot(self, hands_pbn, dealer, vul):
        return ben_robot(self.ben, hands_pbn, dealer, vul)

    def play(self, hands_pbn, dealer: int, vul, calls, lead, k: int, board=None,
             carding_seats=None, lead_reason: str = "fixed", cell=None, constraints=None):
        """[(seat, card, reason)] for the lead and k complete tricks; lead None = BEN leads.
        self.sec_tricks holds the cumulative seconds after each complete trick."""
        ben, ctx = self.ben, self.ctx
        t0 = time.time()
        self.sec_tricks = []
        ct = contract(calls, dealer)
        decl = ct["declarer"]
        leader = (decl + 1) % 4
        seats = carding_seats if carding_seats is not None else {leader, (leader + 2) % 4}
        ctx.reset(hands=[ben_env.hand_codes(h) for h in hands_pbn], dealer=dealer, vul=vul,
                  auction=calls, declarer=decl, strain=ct["strain"], level=ct["level"],
                  carding_seats=seats, board=board, cell=cell, constraints=constraints, phase="play")
        auction = ben_env.padded(dealer, calls)
        if lead is None:
            bot = ben.bot_lead(vul, hands_pbn[leader], leader, dealer)
            with ben_env.quiet():
                resp = bot.find_opening_lead(auction, {})
            lead = resp.card.code()
            lead_reason = ctx.take_reason(leader, lead) or hooks.ben_reason(getattr(resp, "who", None))
        log = CardLog(k, ctx, t0=t0)
        self.sec_tricks = log.sec_tricks
        if k == 0:
            log.cards.append((leader, lead, lead_reason))
            return log.cards
        log.add(leader, lead, lead_reason)
        drv = ben.driver(log)
        log.who = lambda: drv.card_responses[-1].who if drv.card_responses else None
        with ben_env.quiet():
            drv.set_deal(board, " ".join(hands_pbn), ben_env.ben_auction_str(dealer, vul, calls), play_only=True)
            bc = ben.bidding.get_contract(drv.auction)
            strain_i, decl_i = ben.bidding.get_strain_i(bc), ben.bidding.get_decl_i(bc)
            if decl_i != decl:
                raise RuntimeError(f"BEN reads declarer {SEATS[decl_i]} from {' '.join(calls)}, we read {SEATS[decl]}")
            drv.contract, drv.strain_i, drv.decl_i = bc, strain_i, decl_i
            try:
                asyncio.run(drv.play(bc, strain_i, decl_i, drv.auction, lead, {"aceking": {}}))
            except _Stop:
                pass
        return log.cards


class _BenPlay:
    """Default engine: BEN loaded once per process, carding and constraints installed after
    the import."""

    def __init__(self, job, out):
        mode = job.get("carding") or "ben"
        seats = hooks.job_carding_seats(job)
        ctx = hooks.CONTEXT
        rc = robot_config(job, out, carding=hooks.carding_token(mode, seats),
                          constraints=hooks.effective_constraints_token(job))
        ben = ben_env.load(rc)
        self.installed = [hooks.install_carding(mode, ctx, seats), hooks.install_constraints(job, ctx)]
        self.player = BenPlayer(ben, ctx, fast=job.get("fast_sleep", True))
        self.cfg = rc.hash
        self.ctx = ctx

    def begin(self, i: int, cell: int, hands, plan: PlayPlan, job) -> None:
        """Per deal, before any robot bids for it: the deal's own cell, constraints and board
        (phase 'bid'), so a robot-completed auction never samples with the previous deal's
        constraints. BenPlayer.play sets phase 'play' per lead."""
        self.ctx.reset(hands=[[int(c) for c in h] for h in hands], dealer=plan.dealer, vul=plan.vul,
                       auction=list(plan.prefix), board=i, cell=cell,
                       phase="bid", constraints=hooks.constraints_for(job, job["cells"].get(cell)))

    @property
    def sec_tricks(self):
        return self.player.sec_tricks

    def robot(self, hands_pbn, dealer, vul):
        return self.player.robot(hands_pbn, dealer, vul)

    def play(self, *args, **kw):
        return self.player.play(*args, **kw)


# --------------------------------------------------------------------------
# rows and main loop
# --------------------------------------------------------------------------

def play_row(i, cell, item: Item, dealer, lead_name, cards, k, key, carding: str = "ben") -> dict:
    ct = contract(item.calls, dealer)
    winners = trick_winners(cards, ct["strain"])
    side = ct["declarer"] % 2
    row = {"i": i, "cell": cell}
    if item.branch is not None:
        row["branch"] = item.branch
    row.update(lead=lead_name, ok=True, auction=item.calls, contract=ct["text"],
               declarer=SEATS[ct["declarer"]],
               cards=[[SEATS[s], card_name(c), r] for s, c, r in cards], k=k,
               tricks=[SEATS[w] for w in winners],
               tricks_decl=sum(1 for w in winners if w % 2 == side), carding=carding)
    if key != lead_name:
        row["lead_key"] = key
    return row


def reject_row(i, cell, item: Item, reason, lead=None, extra=None) -> dict:
    row = {"i": i, "cell": cell}
    if item.branch is not None:
        row["branch"] = item.branch
    row.update(lead=lead, ok=False, reason=reason, auction=item.calls)
    if item.filters:
        row["filters"] = item.filters
    row.update(extra or {})
    return row


def load_auction_rows(job: dict) -> dict:
    """Bid-worker output (job 'auctions': one path or a list) -> {deal id: row}."""
    spec = job["auctions"]
    paths = [spec] if isinstance(spec, str) else list(spec)
    rows = {}
    for p in paths:
        p = job_path(job, p)
        if not os.path.isfile(p):
            raise JobError(f"no bid-worker output at {p}")
        for r in read_rows(p):
            rows[int(r["i"])] = r
    return rows


def run(argv=None, factory=None) -> int:
    """Worker main loop; factory(job, out) -> engine with .cfg, .robot(...), .play(...)."""
    a = parse_args(argv, "python -m robotlab.robots.play_worker")
    tag = f"play {a.worker}/{a.workers}"
    start_watchdog(tag)
    try:
        job = load_job(a.job)
        mode = job.get("carding") or "ben"
        if mode not in hooks.MODES:
            raise JobError(f"carding must be one of {hooks.MODES}, not {mode!r}")
        if factory is None and not hooks.patch_available(mode):   # before a 20 s BEN start
            raise JobError(f"carding {mode!r} needs {hooks.PATCH_MODULE}, which is not there yet")
        hands, cell_of, seeds = load_deals(job["deals"])
        bid_rows = load_auction_rows(job) if job.get("auctions") else None
        ids = shard(len(hands), a.worker, a.workers, a.limit, job.get("indices"))
        if bid_rows is not None:
            ids = [i for i in ids if i in bid_rows]
        keys, of = {}, {}
        for r in read_rows(a.out):
            keys.setdefault(r.get("i"), set()).add(row_key(r))
            if "of" in r:
                of[r.get("i")] = int(r["of"])
        todo = [i for i in ids if i not in of or len(keys.get(i, ())) < of[i]]
        plans = {}
        for i in todo:
            c = int(cell_of[i])
            if c not in plans:
                if c not in job["cells"] and job["cells"]:
                    raise JobError(f"deal {i} has cell {c}, missing from the job's cells")
                plans[c] = play_plan(job, job["cells"].get(c, {}))
        branches = job.get("branches")
    except (JobError, ValueError, KeyError, OSError) as ex:  # a bad job: retrying cannot help
        log(f"{tag}: {type(ex).__name__}: {ex}")
        return EXIT_JOB
    if not todo:
        log(f"{tag}: nothing to do")
        return EXIT_DONE
    try:
        engine = (factory or _BenPlay)(job, a.out)
    except (ben_env.BenError, ValueError) as ex:
        log(f"{tag}: {ex}")
        return EXIT_JOB
    except Exception:
        log(f"{tag}: loading BEN failed\n{traceback.format_exc()}")
        return EXIT_ERROR
    import numpy as np
    log(f"{tag}: {len(todo)} deals, preset {job.get('preset', 'naive')}, "
        f"carding {job.get('carding', 'ben')}, cfg {engine.cfg[:12]}")
    begin = getattr(engine, "begin", None)
    ctx = getattr(engine, "ctx", None)
    experiment = os.environ.get("ROBOTLAB_CARDING_OPTIONS") if mode != "ben" else None
    stop = StopCheck()
    out = RowWriter(a.out)
    new = errors = 0
    bad = set()             # deals with an error: one broken deal must not end the shard
    try:
        for n, i in enumerate(todo):
            if stop():
                log(f"{tag}: STOP file found after {new} deals")
                return EXIT_RECYCLE
            c = int(cell_of[i])
            plan = plans[c]
            np.random.seed(deal_seed(seeds, i))
            hands_pbn = [ben_env.hand_pbn(h) for h in hands[i]]
            done = keys.get(i, set())
            t0 = time.time()
            try:
                if begin is not None:
                    begin(i, c, hands[i], plan, job)
                items = deal_items(plan, bid_rows.get(i) if bid_rows is not None else None,
                                   lambda: engine.robot(hands_pbn, plan.dealer, plan.vul), branches)
                work = []           # (key, row or None, item, lead, group)
                for item in items:
                    ct = contract(item.calls, plan.dealer) if item.reason is None else None
                    reason = item.reason or (None if ct else "passout")
                    if reason is None and plan.declarer is not None and ct["declarer"] != plan.declarer:
                        reason = "declarer_mismatch"
                    if reason is None and plan.leader is not None and (ct["declarer"] + 1) % 4 != plan.leader:
                        reason = "leader_mismatch"
                    if reason:
                        work.append(((i, item.branch, None), reject_row(i, c, item, reason), item, None, None))
                        continue
                    leader = (ct["declarer"] + 1) % 4
                    for code, group, why in leads_for(plan, hands[i][leader], ct["strain"]):
                        key = (i, item.branch, lead_key(plan, code))
                        if why:
                            work.append((key, reject_row(i, c, item, why, card_name(code)), item, None, None))
                        else:
                            work.append((key, None, item, code, group))
            except (MemoryError, KeyboardInterrupt, ben_env.BenExit):  # not about this deal
                raise
            except Exception as ex:
                errors += 1
                bad.add(i)
                err = f"{type(ex).__name__}: {ex}"[:500]
                log(f"{tag}: deal {i}: {err}")
                work = [((i, None, None), reject_row(i, c, Item(None, None), "error", extra={"error": err}),
                         None, None, None)]
            total = len(work)
            auction_cs = constraints_stats(ctx)     # a robot auction's sampling: onto the deal's first row
            for key, row, item, code, group in work:
                if key in done:
                    continue
                if row is None and stop():   # a deal's leads take long; `of` resumes it
                    log(f"{tag}: STOP file found in deal {i}")
                    return EXIT_RECYCLE
                c0 = ben_env.cpu_sec()
                fb0 = sum(ben_env.FALLBACKS.values())
                if row is None:
                    t1 = time.time()
                    try:
                        cards = engine.play(hands_pbn, plan.dealer, plan.vul, item.calls, code, plan.k,
                                            board=i, carding_seats=plan.carding_seats,
                                            lead_reason="fixed", cell=c,
                                            constraints=hooks.constraints_for(job, job["cells"].get(c)))
                        lead_name = card_name(cards[0][1])
                        row = play_row(i, c, item, plan.dealer, lead_name, cards, plan.k, key[2], mode)
                        if group:
                            row["lead_group"] = [card_name(g) for g in group]
                        st = getattr(engine, "sec_tricks", None)
                        if st:
                            row["sec_tricks"] = list(st)
                    except (MemoryError, KeyboardInterrupt, ben_env.BenExit):  # not about this deal
                        raise
                    except Exception as ex:
                        errors += 1
                        bad.add(i)
                        err = f"{type(ex).__name__}: {ex}"[:500]
                        log(f"{tag}: deal {i} lead {key[2]}: {err}")
                        row = reject_row(i, c, item, "error", None if code is None else card_name(code),
                                         {"error": err})
                        if key[2] == "robot":
                            row["lead_key"] = "robot"
                    sec = time.time() - t1
                else:
                    sec = time.time() - t0
                if row.get("ok"):
                    ben_env.trim_heap()
                row.update(of=total, cfg=engine.cfg, sec=round(sec, 2), **row_stats(c0))
                fb = sum(ben_env.FALLBACKS.values()) - fb0
                if fb:
                    row["fallbacks"] = fb   # cards whose sampler needed install_sampler_fallback
                cs = merge_constraints_stats(auction_cs, constraints_stats(ctx))
                auction_cs = None
                if cs:
                    row["constraints_stats"] = cs
                if experiment and row.get("ok"):
                    row["carding_options"] = experiment   # not in cfg: keep such rows out of the bank
                out.write(row)
                if len(bad) >= 5 and len(bad) > 0.2 * (n + 1):
                    raise RuntimeError(f"errors on {len(bad)} of {n + 1} deals")
            new += 1
            if ((a.max_new and new >= a.max_new) or over_memory(new, tag)) and n + 1 < len(todo):
                log(f"{tag}: recycling after {new} deals")
                return EXIT_RECYCLE
    except Exception:
        log(f"{tag}: {traceback.format_exc()}")
        return EXIT_ERROR
    finally:
        out.close()
    log(f"{tag}: shard done ({new} deals, {errors} errors on {len(bad)} deals)")
    return EXIT_DONE


def main(argv=None) -> int:
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
