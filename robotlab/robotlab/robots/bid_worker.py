"""Bidding worker (BEN venv): prefix -> filter decisions -> branches -> robots to the end.

    python -m robotlab.robots.bid_worker --job job.json --out out.jsonl --worker k --workers K
                                         [--limit n] [--max-new m]

Per deal: our fixed prefix, then the robot decisions the spec filters on (computed once and
shared by every branch, so "East really passes" means "this robot passes"), then each of
our alternatives followed by the continuation (we_pass: our side passes, robots bid for the
other seats; robots: robots bid for all four seats). One JSONL row per deal, flushed per row;
a restart skips deals already in the file. Exit 0 = shard done, 3 = stopped after --max-new
new rows (the runner restarts it: BEN leaks memory), 2 = bad job, 1 = unexpected error.

This module also holds the job, shard and auction helpers the play worker shares. Nothing
here imports BEN until main() runs; the auction engine takes the robot as a callable so it
is tested without BEN.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, field

from robotlab.robots import ben_env
from robotlab.robots.ben_env import SEATS, seat_index

EXIT_DONE, EXIT_ERROR, EXIT_JOB, EXIT_RECYCLE = 0, 1, 2, 3
MAX_CALLS = 80          # a real auction ends far earlier; guards against a robot loop
STRAINS = "CDHSN"       # bidding order


class JobError(ValueError):
    """The job file cannot be run as written (exit 2: retrying will not help)."""


def log(msg: str) -> None:
    print(f"[robotlab] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# calls and auctions (unpadded: the first call is the dealer's)
# --------------------------------------------------------------------------

_CALL_ALIASES = {"P": "PASS", "PASS": "PASS", "PAS": "PASS", "X": "X", "D": "X", "DBL": "X",
                 "XX": "XX", "R": "XX", "RDBL": "XX", "REDBL": "XX"}


def norm_call(call) -> str:
    """'p', 'Pass', '1nt', '1SA', 'dbl' -> 'PASS', '1N', '1N', 'X' (BEN's spelling)."""
    s = str(call).strip().upper().replace(" ", "")
    if s in _CALL_ALIASES:
        return _CALL_ALIASES[s]
    m = re.fullmatch(r"([1-7])(NT|SA|N|C|D|H|S)", s)
    if m:
        return m.group(1) + ("N" if m.group(2) in ("NT", "SA") else m.group(2))
    raise JobError(f"not a call: {call!r}")


def next_seat(dealer: int, auction) -> int:
    return (dealer + len(auction)) % 4


def _last_bid(auction):
    for j in range(len(auction) - 1, -1, -1):
        if auction[j] not in ("PASS", "X", "XX"):
            return j, auction[j]
    return None, None


def auction_over(auction) -> bool:
    if len(auction) < 4:
        return False
    if _last_bid(auction)[1] is None:
        return all(c == "PASS" for c in auction)
    return all(c == "PASS" for c in auction[-3:])


def _bid_rank(bid: str) -> int:
    return (int(bid[0]) - 1) * 5 + STRAINS.index(bid[1])


def legal(call: str, auction) -> bool:
    """Whether the next player may make this call."""
    if auction_over(auction):
        return False
    me = len(auction) % 2  # side parity relative to the dealer
    if call == "PASS":
        return True
    j, bid = _last_bid(auction)
    if call in ("X", "XX"):
        if bid is None:
            return False
        tail = auction[j + 1:]
        non_pass = [c for c in tail if c != "PASS"]
        if call == "X":
            return not non_pass and j % 2 != me
        return non_pass == ["X"] and j % 2 == me
    if not re.fullmatch(r"[1-7][CDHSN]", call):
        return False
    return bid is None or _bid_rank(call) > _bid_rank(bid)


def contract(auction, dealer: int) -> dict | None:
    """Final contract of a finished auction, or None when passed out.
    {'level', 'strain' (S H D C N), 'doubled' 0/1/2, 'declarer' seat, 'text' e.g. '4HXS'}"""
    j, bid = _last_bid(auction)
    if bid is None:
        return None
    tail = [c for c in auction[j + 1:] if c != "PASS"]
    doubled = 2 if "XX" in tail else 1 if "X" in tail else 0
    side = j % 2
    first = next(t for t in range(len(auction))
                 if t % 2 == side and auction[t] not in ("PASS", "X", "XX") and auction[t][1] == bid[1])
    decl = (dealer + first) % 4
    text = bid + ("", "X", "XX")[doubled] + SEATS[decl]
    return {"level": int(bid[0]), "strain": bid[1], "doubled": doubled, "declarer": decl, "text": text}


def complete_auction(dealer: int, calls, robot, pass_seats=frozenset()) -> list[str]:
    """Extend an auction to its end: robot(seat, auction) for every seat not in pass_seats."""
    b = list(calls)
    while not auction_over(b):
        if len(b) >= MAX_CALLS:
            raise RuntimeError(f"auction did not end after {MAX_CALLS} calls: {' '.join(b)}")
        s = next_seat(dealer, b)
        call = "PASS" if s in pass_seats else norm_call(robot(s, b))
        if not legal(call, b):
            raise RuntimeError(f"robot {SEATS[s]} made illegal call {call} after {' '.join(b) or '-'}")
        b.append(call)
    return b


# --------------------------------------------------------------------------
# the bidding plan of a cell
# --------------------------------------------------------------------------

@dataclass
class BidPlan:
    dealer: int
    vul: tuple
    prefix: list
    filters: list            # [(seat, frozenset of allowed calls)]
    branches: dict           # key -> call
    continuation: str        # we_pass | robots
    our_seats: frozenset
    robot_seats: frozenset
    values: dict = field(default_factory=dict)

    @property
    def decision_seat(self) -> int:
        return next_seat(self.dealer, list(self.prefix) + [None] * len(self.filters))


_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def fill(obj, values: dict):
    """Replace {name} placeholders with cell values, recursively; workers never see the
    spec, but accepting its templates lets the runner pass them unchanged."""
    if isinstance(obj, str):
        def sub(m):
            if m.group(1) not in values:
                raise JobError(f"no cell value for placeholder {m.group(0)} in {obj!r}")
            v = values[m.group(1)]
            return "-".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)
        return _PLACEHOLDER.sub(sub, obj)
    if isinstance(obj, list):
        return [fill(x, values) for x in obj]
    if isinstance(obj, tuple):
        return tuple(fill(x, values) for x in obj)
    if isinstance(obj, dict):
        return {k: fill(v, values) for k, v in obj.items()}
    return obj


def parse_vul(v) -> tuple:
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return bool(v[0]), bool(v[1])
    s = str(v).strip().lower().replace("-", "").replace("/", "")
    table = {"none": (False, False), "": (False, False), "ns": (True, False), "ew": (False, True),
             "both": (True, True), "all": (True, True)}
    if s in table:
        return table[s]
    raise JobError(f"not a vulnerability: {v!r} (want [ns, ew] or none/ns/ew/both)")


AUCTION_KEYS = ("prefix", "filters", "branches", "continuation")


def cell_setting(job: dict, cell: dict, key: str, default=None):
    """A cell's own value wins over the job-wide one. The auction keys may also sit in an
    'auction' dict, as cells.json writes them: cell, cell.auction, job, job.auction.
    None counts as unset: spec.py writes every key into every cell (a bidding cell carries
    leads/leader/declarer = None), which must not hide the job's value."""
    places = [cell, cell.get("auction"), job, job.get("auction")] if key in AUCTION_KEYS else [cell, job]
    for p in places:
        if isinstance(p, dict) and p.get(key) is not None:
            return p[key]
    return default


def _seats(xs) -> frozenset:
    return frozenset(seat_index(x) for x in xs)


def _filters(raw, values) -> list:
    out = []
    for f in raw or []:
        f = fill(f, values)
        calls = f.get("call", f.get("calls"))
        calls = calls if isinstance(calls, (list, tuple)) else [calls]
        out.append((seat_index(f["seat"]), frozenset(norm_call(c) for c in calls)))
    return out


def bid_plan(job: dict, cell: dict) -> BidPlan:
    """Resolve and check a cell's bidding plan (job-wide settings, cell overrides)."""
    values = dict(cell.get("values") or {})
    dealer = seat_index(cell_setting(job, cell, "dealer", "N"))
    vul = parse_vul(cell_setting(job, cell, "vul", [False, False]))
    prefix = [norm_call(c) for c in fill(list(cell_setting(job, cell, "prefix", []) or []), values)]
    filters = _filters(cell_setting(job, cell, "filters", []), values)
    raw_branches = fill(dict(cell_setting(job, cell, "branches", {}) or {}), values)
    if not raw_branches:
        raise JobError("a bidding job needs at least one branch")
    branches = {str(k): norm_call(v) for k, v in raw_branches.items()}
    continuation = cell_setting(job, cell, "continuation", "we_pass")
    if continuation not in ("we_pass", "robots"):
        raise JobError(f"continuation must be we_pass or robots, not {continuation!r}")
    b = []
    for c in prefix:
        if not legal(c, b):
            raise JobError(f"illegal prefix call {c} after {' '.join(b) or '-'}")
        b.append(c)
    for seat, _ in filters:
        if next_seat(dealer, b) != seat:
            raise JobError(f"filter for {SEATS[seat]} is not the next call after {' '.join(b) or '-'} "
                           f"(dealer {SEATS[dealer]}, {SEATS[next_seat(dealer, b)]} to call)")
        b.append(None)
    decider = next_seat(dealer, b)
    ours = cell_setting(job, cell, "our_seats")
    our_seats = _seats(ours) if ours else frozenset({decider, (decider + 2) % 4})
    robots = cell_setting(job, cell, "robot_seats")
    robot_seats = _seats(robots) if robots else frozenset(range(4)) - our_seats
    if decider not in our_seats:
        raise JobError(f"the decision after the filters is {SEATS[decider]}'s, not one of our seats")
    if any(s not in robot_seats for s, _ in filters):
        raise JobError("every filter seat must be a robot seat")
    return BidPlan(dealer, vul, prefix, filters, branches, continuation, our_seats, robot_seats, values)


def bid_deal(plan: BidPlan, robot) -> dict:
    """Run one deal through the plan. robot(seat, auction) -> call; calls are memoised per
    (seat, auction), so the filter decisions are made once and shared by every branch."""
    memo = {}

    def ask(seat, auction):
        key = (seat, tuple(auction))
        if key not in memo:
            memo[key] = norm_call(robot(seat, list(auction)))
        return memo[key]

    auction = list(plan.prefix)
    calls, ok = [], True
    for seat, allowed in plan.filters:
        call = ask(seat, auction)
        if not legal(call, auction):
            raise RuntimeError(f"robot {SEATS[seat]} made illegal call {call}")
        calls.append(call)
        auction.append(call)
        if call not in allowed or auction_over(auction):
            ok = False
            break
    branches = {}
    if ok:
        pass_seats = plan.our_seats if plan.continuation == "we_pass" else frozenset()
        for key, call in plan.branches.items():
            if not legal(call, auction):
                branches[key] = None
                continue
            branches[key] = complete_auction(plan.dealer, auction + [call], ask, pass_seats)
    return {"filters": calls, "ok": ok, "branches": branches}


# --------------------------------------------------------------------------
# job file, deals, shards, output rows
# --------------------------------------------------------------------------

def job_path(job: dict, p) -> str:
    """A path from the job file: relative ones are relative to the job file's folder, as
    the runner reads them (the worker's cwd is the repo root, not the run directory)."""
    s = str(p)
    base = job.get("_path")
    if base and not os.path.isabs(s) and not ben_env.is_windows_path(s) and not s.startswith(("/", "~")):
        s = os.path.join(os.path.dirname(base), s)
    return ben_env.local_path(s)


def load_job(path) -> dict:
    path = ben_env.local_path(path)
    try:
        with open(path, encoding="utf-8") as f:
            job = json.load(f)
    except (OSError, ValueError) as ex:
        raise JobError(f"cannot read job {path}: {ex}") from ex
    if not isinstance(job, dict) or "deals" not in job:
        raise JobError(f"job {path} has no 'deals'")
    job["_path"] = path
    job["deals"] = job_path(job, job["deals"])
    cells = job.get("cells") or []
    if isinstance(cells, str):
        with open(job_path(job, cells), encoding="utf-8") as f:
            cells = json.load(f)
    if not isinstance(cells, list):
        raise JobError("'cells' must be the cells.json list or a path to it")
    job["cells"] = {int(c.get("index", n)): c for n, c in enumerate(cells)}
    if job.get("config_dir"):
        job["config_dir"] = job_path(job, job["config_dir"])
    return job


def load_deals(path):
    """deals.npz -> (hands (n,4,13) int, cell (n,), seed (n,) or None)."""
    import numpy as np
    with np.load(path, allow_pickle=False) as d:
        hands = d["hands"].astype(int)
        cell = d["cell"].astype(int) if "cell" in d.files else np.zeros(len(hands), dtype=int)
        seed = d["seed"].astype("int64") if "seed" in d.files else None
    return hands, cell, seed


def shard(n: int, worker: int, workers: int, limit=None, indices=None) -> list[int]:
    """This worker's deal ids. --limit n keeps ids < n: deals are shuffled, so a prefix is
    a balanced sample over cells (the reference robot runs on such a prefix)."""
    if not 0 <= worker < workers:
        raise JobError(f"worker {worker} not in 0..{workers - 1}")
    ids = sorted(int(i) for i in indices) if indices is not None else range(n)
    ids = [i for i in ids if 0 <= i < n and (limit is None or i < limit)]
    return [i for pos, i in enumerate(ids) if pos % workers == worker]


def repair_tail(path) -> None:
    """Drop a half-written last line (process killed mid-write) so appends stay valid JSONL."""
    try:
        with open(path, "rb+") as f:
            data = f.read()
            if not data or data.endswith(b"\n"):
                return
            f.truncate(data.rfind(b"\n") + 1)
    except FileNotFoundError:
        return


def read_rows(path) -> list[dict]:
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except FileNotFoundError:
        pass
    return rows


class RowWriter:
    """Append-only JSONL, flushed per row so a killed worker loses at most one row."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        repair_tail(path)
        self.f = open(path, "a", encoding="utf-8", newline="\n")

    def write(self, row: dict) -> None:
        self.f.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def parse_args(argv, prog):
    ap = argparse.ArgumentParser(prog=prog)
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="only deal ids < n")
    ap.add_argument("--max-new", type=int, default=None, help="exit 3 after this many new deals")
    a = ap.parse_args(argv)
    a.out = ben_env.local_path(a.out)
    return a


def robot_config(job: dict, out_path: str, carding: str = "ben", constraints: str = "none"):
    """The worker's RobotConfig; the effective .conf goes next to the output file."""
    home = ben_env.find_ben(job_path(job, job["ben_home"]) if job.get("ben_home") else None)
    out_dir = job.get("config_dir") or os.path.dirname(out_path)
    return ben_env.RobotConfig(home, job.get("preset", "naive"), out_dir=ben_env.local_path(out_dir),
                               onnx=job.get("onnx", "none"), onednn=job.get("onednn", False),
                               carding=carding, constraints=constraints)


def stop_requested() -> bool:
    """The runner's STOP file (ROBOTLAB_STOP_FILE): leave between rows with exit 3."""
    path = os.environ.get("ROBOTLAB_STOP_FILE")
    return bool(path) and os.path.exists(ben_env.local_path(path))


class StopCheck:
    """stop_requested() at most once per `every` seconds (the first call always looks). From
    WSL the STOP file sits on /mnt/c, where a stat costs ~3 ms: a tenth of a naive bidding
    row, more with seven workers queueing on the same 9P server."""

    def __init__(self, every: float = 1.0):
        self.every = every
        self.at = None

    def __call__(self) -> bool:
        now = time.monotonic()
        if self.at is not None and now - self.at < self.every:
            return False
        self.at = now
        return stop_requested()


STOP_GRACE_ENV = "ROBOTLAB_STOP_GRACE"
PID_FILE_ENV = "ROBOTLAB_PID_FILE"
_WATCHING = False


def _remove(path) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def start_watchdog(tag: str, every: float = 5.0) -> None:
    """Make a STOP stop this process even in the middle of a long deal, and tell the
    runner our PID. Terminating wsl.exe on Windows leaves the Linux worker running, so the
    worker writes its own PID to ROBOTLAB_PID_FILE (the runner kills that PID inside WSL;
    the file is removed on a normal exit), and a thread leaves with exit 3 once the STOP
    file has existed for ROBOTLAB_STOP_GRACE seconds (default 75: the runner's grace is 60).
    Rows are flushed whole, so at most the current deal is lost and the runner trims a cut
    row. Called first thing in run(), so a STOP also ends a worker still loading BEN."""
    global _WATCHING
    pid_file = os.environ.get(PID_FILE_ENV)
    if pid_file:
        try:
            p = ben_env.local_path(pid_file)
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(f"{os.getpid()}\n")
            import atexit
            atexit.register(_remove, p)
        except OSError as ex:
            log(f"{tag}: cannot write the PID file {pid_file}: {ex}")
    if _WATCHING or not os.environ.get("ROBOTLAB_STOP_FILE"):
        return
    _WATCHING = True
    try:
        grace = float(os.environ.get(STOP_GRACE_ENV, "75"))
    except ValueError:
        grace = 75.0
    import threading

    def watch():
        seen = None
        while True:
            time.sleep(every)
            if not stop_requested():
                seen = None
                continue
            seen = seen or time.time()
            if time.time() - seen >= grace:
                log(f"{tag}: STOP file present for {grace:.0f} s, leaving mid-deal")
                os._exit(EXIT_RECYCLE)

    threading.Thread(target=watch, name="robotlab-stop-watch", daemon=True).start()


RSS_LIMIT_ENV = "ROBOTLAB_RSS_LIMIT_MB"
MIN_DEALS_BEFORE_RSS_RECYCLE = 3


def over_memory(new: int, tag: str) -> bool:
    """Recycle on memory as well as on deal count: True once this process is resident above
    ROBOTLAB_RSS_LIMIT_MB (set by the runner, default 1200) after at least 3 new deals. BEN's
    play heap follows the largest sample batches it has seen, so the deal count alone either
    recycles too often or lets a ref play worker drift past 1.2 GB."""
    try:
        limit = float(os.environ.get(RSS_LIMIT_ENV) or 0)
    except ValueError:
        limit = 0.0
    if limit <= 0 or new < MIN_DEALS_BEFORE_RSS_RECYCLE:
        return False
    rss = ben_env.rss_mb()
    if rss is not None and rss > limit:
        log(f"{tag}: resident {rss:.0f} MB > {limit:.0f} MB after {new} deals, recycling")
        return True
    return False


def row_stats(c0: float) -> dict:
    """Per-row resource fields: rss (MB, resident, counting the shared TensorFlow and model
    pages in every worker), anon (MB, heap and arrays: what one more worker costs and what
    leaks), cpu (CPU seconds this row used; cpu / sec near 1 means one core)."""
    return {"rss": ben_env.rss_mb(), "anon": ben_env.anon_mb(), "cpu": round(ben_env.cpu_sec() - c0, 2)}


CONSTRAINTS_MODULE = "robotlab.robots.ben_constraints_patch"
_CS_SUMS = ("calls", "drawn", "kept", "topup", "fallback", "skipped")


def constraints_stats(ctx) -> dict | None:
    """The constraints patch's sampler summary for the row just made (``row_stats``: calls,
    layouts drawn and kept, rate, top-ups, fallbacks, skipped calls, seconds, paths), taken so
    the next row counts afresh. None when the patch was never imported in this process (jobs
    without constraints stay exactly as they were), when ``ctx`` is None (test robots), or when
    no sampler call met a constrained seat (naive bidding never samples)."""
    mod = sys.modules.get(CONSTRAINTS_MODULE)
    if mod is None or ctx is None:
        return None
    try:
        return mod.row_stats(ctx) or None
    except Exception as ex:          # a diagnostic never costs a row
        log(f"constraints stats unavailable: {type(ex).__name__}: {ex}")
        return None


def merge_constraints_stats(a: dict | None, b: dict | None) -> dict | None:
    """Two row_stats dicts as one (a play deal's robot auction plus its first lead)."""
    if not a or not b:
        return a or b
    out = {k: int(a.get(k) or 0) + int(b.get(k) or 0) for k in _CS_SUMS}
    out["rate"] = round(out["kept"] / out["drawn"], 4) if out["drawn"] else 0.0
    out["sec"] = round(float(a.get("sec") or 0) + float(b.get("sec") or 0), 3)
    paths = set(filter(None, f"{a.get('paths', '')},{b.get('paths', '')}".split(",")))
    out["paths"] = ",".join(sorted(paths))
    return out


def deal_seed(seeds, i: int) -> int:
    """Seed BEN's global numpy RNG per deal: (spec seed, cell, deal) via gen.py's seed column."""
    return (int(seeds[i]) if seeds is not None else i) & 0xFFFFFFFF


# --------------------------------------------------------------------------
# BEN-backed robot
# --------------------------------------------------------------------------

def ben_robot(ben, hands_pbn, dealer: int, vul):
    """robot(seat, auction) backed by one BotBid per seat for this deal."""
    bots = {}

    def robot(seat, auction):
        if seat not in bots:
            bots[seat] = ben.bot_bid(vul, hands_pbn[seat], seat, dealer)
        with ben_env.quiet():
            resp = bots[seat].bid(ben_env.padded(dealer, auction))
        return resp.bid

    return robot


class _Ben:
    """Default robot factory: loads BEN once per process, then installs the hooks (carding
    is a no-op in bidding unless the job names a mode; constraints when the job has them)."""

    def __init__(self, job, out):
        from robotlab.robots import hooks
        mode = job.get("carding") or "ben"
        seats = hooks.job_carding_seats(job)
        self.ctx = hooks.CONTEXT
        self.rc = robot_config(job, out, carding=hooks.carding_token(mode, seats),
                               constraints=hooks.effective_constraints_token(job))
        self.ben = ben_env.load(self.rc)
        self.installed = [hooks.install_carding(mode, self.ctx, seats), hooks.install_constraints(job, self.ctx)]
        # the doubling presets (naive_x, ref_x): ben_env.load installed robots/ben_double_patch.py with the
        # preset's knob values, which the config text and so the cfg hash carry
        dbl = getattr(self.ben, "double_patch", None)
        if dbl is not None:
            self.installed.append(hooks.Installed("doubling", f"{dbl.mode}:{dbl.knobs.text()}", dbl.uninstall))
            log(f"doubling patch: {dbl.mode}, {dbl.knobs.text()}{' (neutral)' if dbl.neutral else ''}")
        self.cfg = self.rc.hash

    def begin(self, i: int, cell: int, hands, plan, job) -> None:
        """Per deal: what the patches may read (phase 'bid', no declarer yet)."""
        from robotlab.robots import hooks
        self.ctx.reset(hands=[[int(c) for c in h] for h in hands], dealer=plan.dealer, vul=plan.vul,
                       auction=list(plan.prefix), board=i, cell=cell, phase="bid",
                       constraints=hooks.constraints_for(job, job["cells"].get(cell)))

    def robot(self, hands_pbn, dealer, vul):
        return ben_robot(self.ben, hands_pbn, dealer, vul)


def run(argv=None, factory=None) -> int:
    """Worker main loop; factory(job, out) -> object with .cfg and .robot(hands, dealer, vul)
    (tests inject a fake one)."""
    a = parse_args(argv, "python -m robotlab.robots.bid_worker")
    tag = f"bid {a.worker}/{a.workers}"
    start_watchdog(tag)
    try:
        job = load_job(a.job)
        hands, cell_of, seeds = load_deals(job["deals"])
        todo = shard(len(hands), a.worker, a.workers, a.limit, job.get("indices"))
        done = {r.get("i") for r in read_rows(a.out)}
        todo = [i for i in todo if i not in done]
        plans = {}
        for i in todo:
            c = int(cell_of[i])
            if c not in plans:
                if c not in job["cells"] and job["cells"]:
                    raise JobError(f"deal {i} has cell {c}, missing from the job's cells")
                plans[c] = bid_plan(job, job["cells"].get(c, {}))
    except (JobError, ValueError, KeyError, OSError) as ex:  # a bad job: retrying cannot help
        log(f"{tag}: {type(ex).__name__}: {ex}")
        return EXIT_JOB
    if not todo:
        log(f"{tag}: nothing to do")
        return EXIT_DONE
    try:
        robots = (factory or _Ben)(job, a.out)
    except (ben_env.BenError, ValueError) as ex:
        log(f"{tag}: {ex}")
        return EXIT_JOB
    except Exception:
        log(f"{tag}: loading BEN failed\n{traceback.format_exc()}")
        return EXIT_ERROR
    import numpy as np
    log(f"{tag}: {len(todo)} deals, preset {job.get('preset', 'naive')}, cfg {robots.cfg[:12]}")
    begin = getattr(robots, "begin", None)
    ctx = getattr(robots, "ctx", None)
    stop = StopCheck()
    out = RowWriter(a.out)
    new = errors = 0
    try:
        for n, i in enumerate(todo):
            if stop():
                log(f"{tag}: STOP file found after {new} deals")
                return EXIT_RECYCLE
            t0, c0 = time.time(), ben_env.cpu_sec()
            c = int(cell_of[i])
            plan = plans[c]
            np.random.seed(deal_seed(seeds, i))
            row = {"i": i, "cell": c}
            try:
                if begin is not None:
                    begin(i, c, hands[i], plan, job)
                hands_pbn = [ben_env.hand_pbn(h) for h in hands[i]]
                row.update(bid_deal(plan, robots.robot(hands_pbn, plan.dealer, plan.vul)))
            except (MemoryError, KeyboardInterrupt, ben_env.BenExit):  # not about this deal
                raise
            except Exception as ex:  # one bad deal must not stall the shard
                errors += 1
                row.update(ok=False, branches={}, error=f"{type(ex).__name__}: {ex}"[:500])
                log(f"{tag}: deal {i}: {row['error']}")
                if errors >= 5 and errors > 0.2 * (n + 1):
                    raise
            sec = time.time() - t0
            if sec > 0.5 or new % 100 == 99:   # a search ran (heap churn), or now and then
                ben_env.trim_heap()
            row.update(cfg=robots.cfg, sec=round(sec, 2), **row_stats(c0))
            cs = constraints_stats(ctx)
            if cs:
                row["constraints_stats"] = cs
            out.write(row)
            new += 1
            if ((a.max_new and new >= a.max_new) or over_memory(new, tag)) and n + 1 < len(todo):
                log(f"{tag}: recycling after {new} deals")
                return EXIT_RECYCLE
    except Exception:
        log(f"{tag}: {traceback.format_exc()}")
        return EXIT_ERROR
    finally:
        out.close()
    log(f"{tag}: shard done ({new} new deals, {errors} errors)")
    return EXIT_DONE


def main(argv=None) -> int:
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
