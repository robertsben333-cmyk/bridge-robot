"""Hooks: the seam between BEN and our patches (carding agreements, bidding definitions).

BEN plays no signals (its convention card: "Small cards are played randomly"), and its
sampler judges partner's cards with a model that cannot tell a 9 from a 2. To play our
agreements we change two things in BEN without editing it: which card a defender plays
among equally good candidates (signals out), and how much weight a sampled layout gets
given the signals shown (inference in). BEN also reads our spec's calls by its own
GIB-style model; the constraints patch makes its samplers read them by our hand types.
docs/BEN_INTEGRATION.md lists the exact functions and lines.

This module is the stable interface. Both workers call, once per process after BEN is
imported,

    install_carding(mode, context)       -> robotlab.robots.ben_carding_patch.install(mode, context)
    install_constraints(job, context)    -> robotlab.robots.ben_constraints_patch.install(job, context)

and keep CONTEXT (a PlayContext) up to date per deal (bidding) or per (deal, lead) (play),
including the deal's cell and the constraints that apply to it. Each install returns an
object with .uninstall(). Carding modes:

    ben                  BEN's own cards everywhere (no patch)
    ours                 the carding seats play our agreements and read each other's signals;
                         declarer does not read them (BEN's declarer ignores signals)
    ours_declarer_reads  as ours, and declarer (and dummy) read our signals too

Whenever the carding patch picks a card it calls context.note(seat, card, reason), so the
worker logs that reason (att_enc, count_even, sp_low, lead_top_seq, ...). Cards the patch
leaves to BEN are logged as 'ben:<who>' with BEN's own label (Forced, Follow, IMP-calc, ...).

Pure Python: nothing here imports BEN or numpy.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

MODES = ("ben", "ours", "ours_declarer_reads")
PATCH_MODULE = "robotlab.robots.ben_carding_patch"
CONSTRAINTS_MODULE = "robotlab.robots.ben_constraints_patch"
BEN_PREFIX = "ben:"
SEATS = "NESW"


def ben_reason(who) -> str:
    """Reason for a card BEN chose itself, from CardResp.who."""
    return BEN_PREFIX + (str(who) if who not in (None, "") else "?")


def _seat_no(seat) -> int:
    if isinstance(seat, int) and 0 <= seat < 4:
        return seat
    s = str(seat).strip().upper()[:1]
    if s and s in SEATS:
        return SEATS.index(s)
    raise ValueError(f"not a seat: {seat!r}")


class PlayContext:
    """What the patches may read about the deal in hand, in absolute seats (0..3 = N, E, S, W)
    and card codes (suit*13 + rank, rank 0 = ace), plus BEN's relative player index
    (0 lefty, 1 dummy, 2 righty, 3 declarer) for the patched functions, which only see that
    index. The bid worker fills it per deal (phase 'bid', no declarer yet), the play worker
    per (deal, lead) (phase 'play')."""

    def __init__(self):
        self.mode = "ben"
        self.reset()

    def reset(self, *, hands=None, dealer: int = 0, vul=(False, False), auction=(),
              declarer: int | None = None, strain: str | None = None, level: int | None = None,
              carding_seats=(), mode: str | None = None, board=None, cell=None,
              constraints=None, phase: str = "play") -> None:
        self.hands = [list(h) for h in hands] if hands is not None else None
        self.dealer = dealer
        self.vul = tuple(vul)
        self.auction = list(auction)
        self.declarer = declarer
        self.strain = strain            # 'S' 'H' 'D' 'C' or 'N'
        self.level = level
        self.carding_seats = frozenset(carding_seats)
        if mode is not None:
            self.mode = mode
        self.board = board              # deal id, for the patches' own logging
        self.cell = cell                # cell index of the deal
        self.phase = phase              # 'bid' or 'play'
        # {absolute seat: HandType.to_dict()} for the seats whose calls our spec made
        self.constraints = {_seat_no(s): t for s, t in (constraints or {}).items() if t}
        self.cards: list[tuple[int, int, str]] = []
        self._note = None

    # seats -------------------------------------------------------------
    def player_i(self, seat: int) -> int:
        """BEN's relative index of an absolute seat."""
        return (seat - self.declarer - 1) % 4

    def seat(self, player_i: int) -> int:
        """Absolute seat of BEN's relative index."""
        return (self.declarer + 1 + player_i) % 4

    @property
    def declarer_reads(self) -> bool:
        return self.mode == "ours_declarer_reads"

    def uses_ours(self, seat: int) -> bool:
        """This seat plays our agreements."""
        return self.mode != "ben" and seat in self.carding_seats

    def reads_ours(self, seat: int) -> bool:
        """This seat's sampler reads the carding seats' cards by our agreements: their partner
        always (mode ours*), the other side only with ours_declarer_reads."""
        if self.mode == "ben" or not self.carding_seats:
            return False
        return seat in self.carding_seats or self.declarer_reads

    @property
    def trump(self) -> int | None:
        return None if self.strain in (None, "N") else "SHDC".index(self.strain)

    # play history ------------------------------------------------------
    def record(self, seat: int, card: int, reason: str) -> None:
        self.cards.append((seat, card, reason))

    @property
    def trick_no(self) -> int:
        """1-based number of the trick the next card belongs to."""
        return len(self.cards) // 4 + 1

    @property
    def current_trick(self) -> list[tuple[int, int, str]]:
        return self.cards[len(self.cards) - len(self.cards) % 4:]

    def played_by(self, seat: int) -> list[int]:
        return [c for s, c, _ in self.cards if s == seat]

    # reasons -----------------------------------------------------------
    def note(self, seat: int, card: int, reason: str) -> None:
        """The patch chose this card for this seat, for this reason."""
        self._note = (seat, card, reason)

    def take_reason(self, seat: int, card: int) -> str | None:
        """The noted reason if it is about this very card, and clear it either way, so a
        note can never leak onto a later card."""
        n, self._note = self._note, None
        if n and n[0] == seat and n[1] == card:
            return n[2]
        return None


CONTEXT = PlayContext()


@dataclass
class Installed:
    mode: str
    token: str
    uninstall: Callable[[], None]


def _package() -> Path:
    return Path(__file__).resolve().parents[1]


def _digest(files, extra: str = "") -> str:
    h = hashlib.sha1()
    for p in files:
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    h.update(extra.encode())
    return h.hexdigest()[:12]


def _module_available(name: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _call_install(module: str, what: str, *args):
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as ex:
        if ex.name != module:
            raise
        raise RuntimeError(f"{what} needs {module.replace('.', '/')}.py") from ex
    handle = mod.install(*args)
    return getattr(handle, "uninstall", None) or (lambda: None)


# --------------------------------------------------------------------------
# carding
# --------------------------------------------------------------------------

def _carding_files() -> list[Path]:
    pkg = _package()
    files = sorted((pkg / "carding").glob("*.py")) + sorted((pkg / "carding").glob("*.yaml"))
    patch = pkg / "robots" / "ben_carding_patch.py"
    return [p for p in files + [patch] if p.is_file()]


def carding_seats_key(seats) -> str:
    """Canonical text for a carding_seats setting: 'defenders' (the default), or sorted
    seat letters. A dict {cell: seats} (per-cell settings) is written cell by cell."""
    if isinstance(seats, dict):
        return ";".join(f"{k}:{carding_seats_key(v)}" for k, v in sorted(seats.items(), key=lambda kv: str(kv[0])))
    if not seats:
        return "defenders"
    return "".join(sorted({SEATS[_seat_no(s)] for s in seats}, key=SEATS.index))


def carding_token(mode: str, seats=None) -> str:
    """The carding part of the robot config hash: 'ben', or the mode plus a digest of our
    agreements, the patch and the carding seats, so editing agreements.yaml or playing our
    carding with other seats gives a new robot identity."""
    if mode == "ben":
        return "ben"
    if mode not in MODES:
        raise ValueError(f"carding mode must be one of {MODES}, not {mode!r}")
    return f"{mode}@{_digest(_carding_files(), 'seats=' + carding_seats_key(seats))}"


def job_carding_seats(job: dict):
    """The carding seats a job asks for: the job-wide value, plus any cell overrides."""
    seats = job.get("carding_seats")
    cells = job.get("cells") or {}
    items = cells.items() if isinstance(cells, dict) else enumerate(cells)
    per_cell = {int(c.get("index", k)): c["carding_seats"] for k, c in items
                if isinstance(c, dict) and c.get("carding_seats")}
    if per_cell:
        return {"job": seats or [], **{str(k): v for k, v in per_cell.items()}}
    return seats


def patch_available(mode: str) -> bool:
    """Whether install_carding(mode) can find its patch, checked without importing it, so
    a worker can refuse the job before spending a BEN start on it."""
    return mode == "ben" or _module_available(PATCH_MODULE)


def install_carding(mode: str = "ben", context: PlayContext | None = None, seats=None) -> Installed:
    """Install a carding mode into the BEN already imported in this process.
    'ben' changes nothing; any other mode is delegated to ben_carding_patch.install."""
    if mode not in MODES:
        raise ValueError(f"carding mode must be one of {MODES}, not {mode!r}")
    ctx = CONTEXT if context is None else context
    ctx.mode = mode
    if mode == "ben":
        return Installed("ben", "ben", lambda: None)
    undo = _call_install(PATCH_MODULE, f"carding mode {mode!r}", mode, ctx)
    return Installed(mode, carding_token(mode, seats), undo)


# --------------------------------------------------------------------------
# constraints (our bidding definitions inside BEN's samplers)
# --------------------------------------------------------------------------

def _cells(job: dict) -> list[tuple[int, dict]]:
    cells = job.get("cells") or {}
    items = cells.items() if isinstance(cells, dict) else enumerate(cells)
    return sorted(((int(c.get("index", k)) if isinstance(c, dict) else int(k), c) for k, c in items
                   if isinstance(c, dict)), key=lambda kc: kc[0])


def constraints_for(job: dict, cell: dict | None) -> dict:
    """{seat letter: HandType.to_dict()} for one cell: the cell's own 'constraints' when it
    has them (null counts as unset), else the job's. Empty when nothing is constrained."""
    for place in (cell or {}, job):
        value = place.get("constraints") if isinstance(place, dict) else None
        if value is not None:
            return {SEATS[_seat_no(s)]: t for s, t in value.items() if t}
    return {}


def has_constraints(job: dict) -> bool:
    return bool(constraints_for(job, None)) or any(constraints_for(job, c) for _, c in _cells(job))


_TOP_IMPORT = re.compile(r"^from[ \t]+(\.+|robotlab\b\.?)([\w.]*)[ \t]+import[ \t]+\(?([\w ,]*)", re.M)


def _imported_files(path: Path, root: Path) -> list[Path]:
    """robotlab modules a file imports at top level (``from .x import``, ``from robotlab.x
    import``, ``from robotlab import x``), as existing files under ``root`` (the package)."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out = []
    for dots, name, names in _TOP_IMPORT.findall(text):
        if dots.startswith("."):
            base = path.parent
            for _ in range(len(dots) - 1):
                base = base.parent
        else:
            base = root
        parts = [p for p in name.split(".") if p]
        mod = base.joinpath(*parts) if parts else base
        cands = [mod.with_suffix(".py")] if parts else []
        cands += [mod / f"{n.strip()}.py" for n in names.split(",") if n.strip()]   # from pkg import module
        out += [c for c in cands if c.is_file()]
    return out


def constraint_files(root: Path | None = None) -> list[Path]:
    """What the constraints patch evaluates besides its own file: robotlab/handtypes.py and the
    robotlab modules it imports (core/cards, core/dealer, core/scenario), found by following
    top-level imports from the patch, so a new dependency is covered without editing this list.
    Read from this checkout (``root``, default the package this file belongs to)."""
    root = root or Path(__file__).resolve().parents[1]
    seeds = [root / "robots" / "ben_constraints_patch.py", root / "handtypes.py"]
    seen: dict[Path, None] = {}
    todo = [p for p in seeds if p.is_file()]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen[p] = None
        todo += _imported_files(p, root)
    return sorted((p for p in seen if p.name != "ben_constraints_patch.py"),
                  key=lambda p: p.relative_to(root).as_posix())


def _patch_version(patch: Path) -> str:
    """ben_constraints_patch.PATCH_VERSION, read from the file (this module imports no numpy)."""
    try:
        m = re.search(r"^PATCH_VERSION\s*=\s*([^\s#]+)", patch.read_text(encoding="utf-8"), re.M)
    except OSError:
        return "?"
    return m.group(1) if m else "?"


def constraints_token(job: dict) -> str:
    """The constraints part of the robot identity: 'none', or a digest over the canonical
    JSON of every cell's constraints, the patch file, its PATCH_VERSION, and the predicate
    code it evaluates (``constraint_files``: handtypes.py and the core modules behind it).
    One token per job, so every row of a run carries the same cfg (shards from other
    machines are merged on it)."""
    if not has_constraints(job):
        return "none"
    per_cell = {str(k): constraints_for(job, c) for k, c in _cells(job)} or {"job": constraints_for(job, None)}
    text = json.dumps(per_cell, sort_keys=True, separators=(",", ":"), default=str)
    patch = _package() / "robots" / "ben_constraints_patch.py"
    files = ([patch] if patch.is_file() else []) + constraint_files()
    return "c@" + _digest(files, f"{text};patch_version={_patch_version(patch)}")


def constraints_available() -> bool:
    return _module_available(CONSTRAINTS_MODULE)


def effective_constraints_token(job: dict) -> str:
    """The token the rows will carry: 'none' when the job has no constraints or the patch is
    not there (then BEN reads the calls by its own model, the same robot as without them)."""
    if not has_constraints(job) or not constraints_available():
        return "none"
    return constraints_token(job)


def _log(msg: str) -> None:
    import sys
    print(f"[robotlab] {msg}", file=sys.stderr, flush=True)


def install_constraints(job: dict, context: PlayContext | None = None) -> Installed:
    """Make BEN's samplers read our spec's calls by our hand types. A job without
    constraints installs nothing, and so does a job with constraints while
    robots/ben_constraints_patch.py is missing (logged: BEN then reads those calls by its own
    model, and the rows' cfg says 'none'). The patch gets the loaded job (cells as
    {index: cell}) and the context, whose .constraints / .cell / .phase the workers set per
    deal."""
    ctx = CONTEXT if context is None else context
    if not has_constraints(job):
        _log("constraints: none in this job, no patch")
        return Installed("none", "none", lambda: None)
    if not constraints_available():
        seats = sorted({s for _, c in _cells(job) for s in constraints_for(job, c)} | set(constraints_for(job, None)))
        _log(f"constraints: the job constrains {','.join(seats)} but {CONSTRAINTS_MODULE} is missing; "
             f"BEN reads those calls by its own model")
        return Installed("none", "none", lambda: None)
    undo = _call_install(CONSTRAINTS_MODULE, "a job with constraints", job, ctx)
    token = constraints_token(job)
    _log(f"constraints: patch installed ({token})")
    return Installed("constraints", token, undo)
