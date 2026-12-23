"""BEN at the robot boundary: find it, write the preset config, hash it, import it quietly.

Both sides import this module. Host code (runner, bench, estimate) uses the pure parts:
path translation for WSL, the worker environment, presets, config text and hash. Only
``load()`` imports BEN, and only inside the BEN venv (Python 3.12), so importing this
file never pulls in TensorFlow. See docs/BEN_INTEGRATION.md for why each preset key is set.

Command line (inside the BEN venv, repo root on PYTHONPATH):
    python -m robotlab.robots.ben_env info     [--ben PATH]
    python -m robotlab.robots.ben_env selftest [--ben PATH] [--preset naive] [--out DIR]
"""

from __future__ import annotations

import configparser
import contextlib
import hashlib
import io
import json
import ntpath
import os
import re
import shlex
import subprocess
import sys
import time

SEATS = "NESW"
SUITS = "SHDC"
RANKS = "AKQJT98765432"
PRESETS = ("naive", "ref", "full", "naive_x", "ref_x")
ONNX_MODES = ("none", "play", "all")

# The documented reference commit; BEN_INTEGRATION.md line numbers refer to it.
BEN_REFERENCE_COMMIT = "64dffac1187713d30896dc3a6d43a6e7986e5b32"


class BenError(RuntimeError):
    """BEN cannot be found, configured or imported."""


# --------------------------------------------------------------------------
# cards, hands and auctions at the boundary (pure, no robotlab.core import)
# --------------------------------------------------------------------------

def seat_index(seat) -> int:
    if isinstance(seat, int):
        if 0 <= seat < 4:
            return seat
    elif isinstance(seat, str) and seat.strip().upper()[:1] in SEATS and seat.strip():
        return SEATS.index(seat.strip().upper()[0])
    raise ValueError(f"not a seat: {seat!r}")


def card_code(name: str) -> int:
    """'SA' -> 0, 'C2' -> 51. Accepts 'S10' and the rank-first form 'AS'."""
    s = str(name).strip().upper().replace("10", "T")
    if len(s) == 2 and s[0] in SUITS and s[1] in RANKS:
        return SUITS.index(s[0]) * 13 + RANKS.index(s[1])
    if len(s) == 2 and s[1] in SUITS and s[0] in RANKS:
        return SUITS.index(s[1]) * 13 + RANKS.index(s[0])
    raise ValueError(f"not a card: {name!r}")


def card_name(code: int) -> str:
    code = int(code)
    return SUITS[code // 13] + RANKS[code % 13]


def hand_pbn(codes) -> str:
    """Card codes -> BEN's 'AKQ.T98.765.432' (spades first, ranks high to low)."""
    suits = [[], [], [], []]
    for c in sorted(int(x) for x in codes):
        suits[c // 13].append(RANKS[c % 13])
    return ".".join("".join(s) for s in suits)


def hand_codes(pbn: str) -> list[int]:
    parts = pbn.strip().split(".")
    if len(parts) != 4:
        raise ValueError(f"not a PBN hand: {pbn!r}")
    return sorted(s * 13 + RANKS.index(r) for s, part in enumerate(parts) for r in part.upper())


def vul_name(vul) -> str:
    """[ns, ew] booleans -> the vulnerability word BEN's DealData parses."""
    ns, ew = bool(vul[0]), bool(vul[1])
    return {(False, False): "None", (True, False): "N-S", (False, True): "E-W", (True, True): "Both"}[(ns, ew)]


def ben_auction_str(dealer: int, vul, calls) -> str:
    """'S None 1N P 3N P P P' for Driver.set_deal. BEN turns 'P' into 'PASS' with a plain
    str.replace, so PASS must go in as 'P' (a literal 'PASS' would become 'PASSASS')."""
    body = " ".join("P" if c == "PASS" else c for c in calls)
    return f"{SEATS[dealer]} {vul_name(vul)} {body}".strip()


def padded(dealer: int, calls) -> list[str]:
    """BEN's auction list: one PAD_START per seat before the dealer, then the calls."""
    return ["PAD_START"] * dealer + list(calls)


# --------------------------------------------------------------------------
# paths: Windows host <-> WSL worker
# --------------------------------------------------------------------------

_DRIVE = re.compile(r"^([A-Za-z]):[\\/]?(.*)$")
_UNC_WSL = re.compile(r"^[\\/]{2}wsl(?:\$|\.localhost)[\\/]([^\\/]+)(?:[\\/](.*))?$", re.I)
_MNT = re.compile(r"^/mnt/([a-z])(?:/(.*))?$")


def is_windows_path(p: str) -> bool:
    return bool(_DRIVE.match(str(p))) or bool(_UNC_WSL.match(str(p)))


def to_wsl(p) -> str:
    """'C:\\a b\\x' -> '/mnt/c/a b/x'; '\\\\wsl$\\Ubuntu\\home\\x' -> '/home/x'; POSIX unchanged."""
    s = str(p)
    m = _UNC_WSL.match(s)
    if m:
        return "/" + (m.group(2) or "").replace("\\", "/").strip("/")
    m = _DRIVE.match(s)
    if m:
        rest = m.group(2).replace("\\", "/").strip("/")
        return f"/mnt/{m.group(1).lower()}" + (f"/{rest}" if rest else "")
    return s


def to_windows(p, distro: str = "Ubuntu") -> str:
    """'/mnt/c/a/x' -> 'C:\\a\\x'; other POSIX paths -> '\\\\wsl.localhost\\<distro>\\...'."""
    s = str(p)
    if _DRIVE.match(s) or _UNC_WSL.match(s):
        return s
    m = _MNT.match(s)
    if m:
        rest = (m.group(2) or "").replace("/", "\\")
        return f"{m.group(1).upper()}:\\{rest}"
    if s.startswith("/"):
        return f"\\\\wsl.localhost\\{distro}" + s.replace("/", "\\")
    return s


def split_prefix(prefix) -> list[str]:
    """ROBOTLAB_BEN_PYTHON as argv. Strings are split like a shell but keep backslashes,
    so 'C:\\x y\\python.exe' must be quoted when it contains spaces."""
    if prefix is None:
        return []
    if isinstance(prefix, (list, tuple)):
        return [str(x) for x in prefix]
    parts = shlex.split(str(prefix), posix=False)
    return [x[1:-1] if len(x) >= 2 and x[0] == x[-1] and x[0] in "\"'" else x for x in parts]


def uses_wsl(prefix) -> bool:
    argv = split_prefix(prefix)
    if not argv:
        return False
    exe = ntpath.basename(argv[0]).lower()
    return exe in ("wsl", "wsl.exe")


def for_worker(path, prefix) -> str:
    """A host path as the worker python will see it."""
    return to_wsl(path) if uses_wsl(prefix) else str(path)


def local_path(p) -> str:
    """A path from a job file or the command line, made absolute for this process.
    Workers accept Windows paths even when they run in WSL, so a runner that forgot to
    translate still works."""
    s = str(p)
    if os.name != "nt" and is_windows_path(s):
        s = to_wsl(s)
    elif os.name == "nt" and _MNT.match(s):
        s = to_windows(s)
    return os.path.abspath(os.path.expanduser(s))


# --------------------------------------------------------------------------
# process environment
# --------------------------------------------------------------------------

# One thread per worker process; the runner starts one process per core.
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "TF_NUM_INTRAOP_THREADS": "1",
    "TF_NUM_INTEROP_THREADS": "1",
    "TF_CPP_MIN_LOG_LEVEL": "3",
    "GRPC_VERBOSITY": "ERROR",
    "GLOG_minloglevel": "2",
}

# Only effective when set before the interpreter starts, so the runner applies them.
# MALLOC_ARENA_MAX caps glibc's per-thread arenas, which otherwise keep freed numpy
# blocks from the play sampler and make RSS ratchet up between recycles.
LAUNCH_ENV = {
    "MALLOC_ARENA_MAX": "2",
    "PYTHONUNBUFFERED": "1",
    "PYTHONIOENCODING": "utf-8",
}


def worker_env(prefix, repo_root, base=None, onednn: bool = False) -> dict:
    """Environment for a worker subprocess. wsl.exe passes only the variables named in
    WSLENV, and translates the ones flagged /p, so PYTHONPATH can stay a Windows path."""
    env = dict(os.environ if base is None else base)
    add = dict(THREAD_ENV)
    add.update(LAUNCH_ENV)
    add["TF_ENABLE_ONEDNN_OPTS"] = "1" if onednn else "0"
    env.update(add)
    root = str(repo_root)
    if uses_wsl(prefix):
        env["PYTHONPATH"] = root
        names = ["PYTHONPATH/p"] + sorted(add)
        old = [x for x in env.get("WSLENV", "").split(":") if x]
        keep = [x for x in old if x.split("/")[0] not in {n.split("/")[0] for n in names}]
        env["WSLENV"] = ":".join(keep + names)
    else:
        old = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = root + (os.pathsep + old if old else "")
    return env


def thread_env(onednn: bool = False) -> None:
    """Pin threads and TensorFlow's oneDNN switch for this process, before TF is imported.
    BEN's own entry points (game.py, gameserver.py, gameapi.py) set oneDNN off; we do the
    same by default so results match BEN run the normal way."""
    for k, v in THREAD_ENV.items():
        os.environ.setdefault(k, v)
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1" if onednn else "0"


def rss_mb() -> float | None:
    """Resident memory of this process in MB (for tuning --max-new recycling)."""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / 2**20, 1)
    except (OSError, ValueError, AttributeError, IndexError):
        pass
    try:
        import psutil  # in BEN's requirements
        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:
        return None


def uss_mb() -> float | None:
    """Private memory of this process in MB (Private_Clean + Private_Dirty). Careful: clean
    pages of a shared library count as private while no other process maps them, so this
    jumps when the other workers exit; anon_mb() is the stable measure of growth."""
    v = _smaps_kb(("Private_Clean:", "Private_Dirty:"))
    if v is not None:
        return round(v / 1024, 1)
    try:
        import psutil
        return round(psutil.Process().memory_full_info().uss / 2**20, 1)
    except Exception:
        return None


def anon_mb() -> float | None:
    """Resident anonymous memory of this process in MB (RssAnon): heap, numpy arrays,
    TensorFlow buffers. This is what one more worker costs and what leaks; the ~400 MB of
    TensorFlow and model code are file pages shared by every worker (RSS counts them in
    every process). Read from /proc/self/status (~0.05 ms; smaps_rollup takes ~15 ms in a
    BEN process, too much for a 40 ms naive bidding row)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


_LIBC = None


def trim_heap() -> None:
    """Hand freed heap back to the OS (glibc malloc_trim). BEN's play sampler allocates and
    frees ~100 MB of numpy arrays per card; without this the heap of a ref play worker sits
    ~110 MB higher (measured: 570-615 MB against 660-730 MB anonymous memory over 12 leads)
    and creeps up with fragmentation. A few ms; no effect on any card. No-op off glibc."""
    global _LIBC
    if _LIBC is False or not sys.platform.startswith("linux"):
        return
    try:
        if _LIBC is None:
            import ctypes
            _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.malloc_trim(0)
    except Exception:
        _LIBC = False


def _smaps_kb(keys) -> int | None:
    try:
        with open("/proc/self/smaps_rollup") as f:
            return sum(int(line.split()[1]) for line in f if line.startswith(keys))
    except (OSError, ValueError, IndexError):
        return None


def cpu_sec() -> float:
    """CPU seconds this process used so far (all threads): CPU / wall per row shows whether
    a worker really stays on one core."""
    t = os.times()
    return t.user + t.system


def thread_count() -> int | None:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    try:
        import threading
        return threading.active_count()
    except Exception:
        return None


def glibc_version() -> str | None:
    try:
        return os.confstr("CS_GNU_LIBC_VERSION").split()[-1]
    except (AttributeError, ValueError, OSError):
        return None


# --------------------------------------------------------------------------
# finding BEN
# --------------------------------------------------------------------------

def _is_ben(path) -> bool:
    return bool(path) and os.path.isfile(os.path.join(path, "src", "botbidder.py"))


def find_ben(explicit=None) -> str:
    """BEN checkout as seen by this python: explicit, $ROBOTLAB_BEN_HOME, $BEN_HOME, ~/ben.
    Never the read-only reference copy in ../_ext/ben: load() works inside BEN's src
    directory and BEN appends files there."""
    tried = []
    for cand in (explicit, os.environ.get("ROBOTLAB_BEN_HOME"), os.environ.get("BEN_HOME"), "~/ben"):
        if not cand:
            continue
        p = local_path(cand)
        tried.append(p)
        if _is_ben(p):
            return p
        if explicit and cand == explicit:
            raise BenError(f"no BEN checkout at {p} (expected src/botbidder.py)")
    raise BenError("BEN not found; set ROBOTLAB_BEN_HOME. Tried: " + ", ".join(tried))


def ben_commit(home) -> str:
    """HEAD commit of a BEN checkout, read from .git without calling git; a checkout without
    .git (a container image) names it in ROBOTLAB_BEN_COMMIT."""
    found = _git_head(home)
    if found == "unknown" and os.environ.get("ROBOTLAB_BEN_COMMIT"):
        return os.environ["ROBOTLAB_BEN_COMMIT"].strip()
    return found


def _git_head(home) -> str:
    git = os.path.join(home, ".git")
    try:
        if os.path.isfile(git):  # worktree: 'gitdir: <path>'
            with open(git, encoding="utf-8") as f:
                git = os.path.join(home, f.read().split(":", 1)[1].strip())
        with open(os.path.join(git, "HEAD"), encoding="utf-8") as f:
            head = f.read().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(":", 1)[1].strip()
        ref_file = os.path.join(git, *ref.split("/"))
        if os.path.isfile(ref_file):
            with open(ref_file, encoding="utf-8") as f:
                return f.read().strip()
        with open(os.path.join(git, "packed-refs"), encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    except (OSError, IndexError):
        pass
    return "unknown"


# --------------------------------------------------------------------------
# presets and config
# --------------------------------------------------------------------------

# The three robots. Each is BEN's own default.conf (onnx.conf with onnx: all) plus the keys
# below; docs/notes/robot_timings.md has the measured speed and RAM of each.
#
#   naive  bidding by the network alone: search_threshold 1.1 never triggers a search,
#          min_passout_candidates 1 and check_final_contract off (both would sample and
#          run DD on a pass), EPBot off, the 'dde' network instead of DD wherever BEN
#          estimates tricks; robot opening lead by the lead network (lead.double_dummy off).
#          Card play by the networks alone (play_nn_only); BEN still samples before every
#          card, so the samples are cut to 20/500, which changes no card.
#   ref    BEN's own bidding search on 60 sample hands with DD (default 200 / 30000 boards),
#          EPBot off: no consultation on every bid, no EPBot rollouts, no EPBot ace counting.
#          Everything else of the search stays as shipped (min_passout_candidates 2,
#          check_final_contract with 20 samples, bidding quality, adjustments). Card play by
#          BEN's sampler + DD on 60 sample hands drawn from 2000 boards (default 200 from
#          5000), SuitC for declarer, no PIMC and no ACE (both work to a time budget, so
#          their cards depend on the machine's speed).
#   full   default.conf as shipped: EPBot consulted on every bid and in rollouts, 200
#          samples, PIMC where BGADLL loads, SuitC.
#
# Every preset: one thread for DDS (BEN's pool and our DDSolver(max_threads=1)), PIMC and
# ACE, plus TF/BLAS/OMP pinned to one thread by THREAD_ENV, so a worker uses one core.

NN_ONLY = "[1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1]"
BBA_KEYS = ("use_bba", "consult_bba", "use_bba_rollout", "use_bba_to_count_aces")

# Every preset: one thread for DDS, PIMC and ACE (one worker process per core).
COMMON = {
    ("dds", "dds_max_threads"): "1",
    ("pimc", "pimc_max_threads"): "1",
    ("ace", "ace_threads"): "1",
}

# EPBot (BBA) off: default.conf consults it on every bid (botbidder.py:892-905), bids every
# search sample to the end with it (use_bba_rollout) and lets it answer keycard asks. With it
# on, a 'ref' deal took 9-17 s instead of ~2 s, and BotBid then needs BBA/CC on disk.
BBA_OFF = {
    ("models", "use_bba"): "False",
    ("models", "consult_bba"): "False",
    ("models", "use_bba_rollout"): "False",
    ("models", "use_bba_to_count_aces"): "False",
}
PIMC_ACE_OFF = {
    ("pimc", "pimc_use_declaring"): "False",
    ("pimc", "pimc_use_defending"): "False",
    ("ace", "ace_use_declaring"): "False",
    ("ace", "ace_use_defending"): "False",
}

PRESET_OVERRIDES = {
    # Neural network only, EPBot off. play_nn_only ignores the play samples, but game.py
    # samples before every card anyway; fewer samples make that wasted step cheap without
    # changing a card (208 of 208 cards identical, BEN_WINDOWS.md). SuitC is never reached
    # on the network-only path; off keeps CardPlayer from loading it.
    "naive": {
        **BBA_OFF,
        ("bidding", "search_threshold"): NN_ONLY,
        ("bidding", "check_final_contract"): "False",
        ("bidding", "min_passout_candidates"): "1",
        ("eval", "double_dummy_calculator"): "False",
        ("eval", "estimator"): "dde",
        ("lead", "double_dummy"): "False",
        ("sampling", "sample_hands_auction"): "60",
        ("sampling", "sample_boards_for_auction"): "10000",
        ("sampling", "sample_hands_opening_lead"): "60",
        ("cardplay", "play_nn_only"): "True",
        ("cardplay", "sample_hands_play"): "20",
        ("cardplay", "sample_boards_for_play"): "500",
        ("cardplay", "use_suitc"): "False",
        **PIMC_ACE_OFF,
    },
    # BEN's own search on 60 sample hands with DD, without EPBot; card play by BEN's sampler
    # and DD on 60 samples, SuitC for declarer, no PIMC/ACE (time-budgeted, so machine
    # dependent). Reproducible, ~2 s per bidding deal (docs/notes/robot_timings.md).
    "ref": {
        **BBA_OFF,
        ("sampling", "sample_hands_auction"): "60",
        ("sampling", "sample_boards_for_auction"): "10000",
        ("cardplay", "sample_hands_play"): "60",
        # BEN draws 5000 boards before every card and scores them all with its bidding
        # network; for 60 kept hands 2000 suffice. 30% faster per lead, and the worker's
        # heap stays ~150 MB lower (5000 boards grew it ~17 MB per lead played).
        ("cardplay", "sample_boards_for_play"): "2000",
        ("cardplay", "use_suitc"): "True",
        **PIMC_ACE_OFF,
    },
    # BEN default.conf as shipped: EPBot consulted and in rollouts, 200 samples, PIMC where
    # BGADLL loads, SuitC.
    "full": {},
}
# naive and ref plus the doubling patch (robots/ben_double_patch.py): the same BEN keys, and a
# [robotlab_doubling] section with the knob values, so they carry their own cfg hash.
PRESET_OVERRIDES["naive_x"] = PRESET_OVERRIDES["naive"]
PRESET_OVERRIDES["ref_x"] = PRESET_OVERRIDES["ref"]

PLAY_MODEL_KEYS = ("lefty_nt", "dummy_nt", "righty_nt", "decl_nt",
                   "lefty_suit", "dummy_suit", "righty_suit", "decl_suit")


def base_config(home, onnx: str = "none") -> str:
    name = "onnx.conf" if onnx == "all" else "default.conf"
    path = os.path.join(home, "src", "config", name)
    if not os.path.isfile(path):
        raise BenError(f"missing BEN config {path}")
    return path


def preset_overrides(preset: str, *, native: dict | None = None, onnx: str = "none",
                     platform: str | None = None) -> dict:
    """(section, key) -> value for a preset, after what this platform can load."""
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {PRESETS}, not {preset!r}")
    if onnx not in ONNX_MODES:
        raise ValueError(f"onnx must be one of {ONNX_MODES}, not {onnx!r}")
    out = dict(COMMON)
    out.update(PRESET_OVERRIDES[preset])
    if onnx == "play":
        for k in PLAY_MODEL_KEYS:
            out[("cardplay", k)] = f"models/onnx/{k}.onnx"
    native = native or {}
    if native.get("bba") is False:
        for k in BBA_KEYS:
            out[("models", k)] = "False"
    if native.get("pimc") is False:
        out[("pimc", "pimc_use_declaring")] = "False"
        out[("pimc", "pimc_use_defending")] = "False"
    if native.get("suitc") is False:
        out[("cardplay", "use_suitc")] = "False"
    # ACE needs libbcalcdds, Windows only; game.py turns it off elsewhere at run time.
    if (platform or sys.platform) != "win32":
        out[("ace", "ace_use_declaring")] = "False"
        out[("ace", "ace_use_defending")] = "False"
    return out


def config_text(home, preset: str, *, onnx: str = "none", onednn: bool = False,
                native: dict | None = None, platform: str | None = None) -> str:
    """The effective BEN config: BEN's own file plus the preset keys, plus a [robotlab]
    section BEN ignores. The text is what gets hashed, so everything that changes robot
    behaviour (oneDNN, ONNX, which native engines loaded) is written into it."""
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    cp.optionxform = str  # keep BEN's key case; BEN reads with the default (lowercasing) parser
    with open(base_config(home, onnx), encoding="utf-8") as f:
        cp.read_file(f)
    for (sec, key), val in preset_overrides(preset, native=native, onnx=onnx, platform=platform).items():
        if not cp.has_section(sec):
            cp.add_section(sec)
        cp.set(sec, key, val)
    if cp.has_section("robotlab"):
        cp.remove_section("robotlab")
    cp.add_section("robotlab")
    cp.set("robotlab", "preset", preset)
    cp.set("robotlab", "base", os.path.basename(base_config(home, onnx)))
    cp.set("robotlab", "onnx", onnx)
    cp.set("robotlab", "onednn", str(bool(onednn)))
    for k in ("dds3", "bba", "pimc", "suitc"):
        if native and k in native:
            cp.set("robotlab", k, "on" if native[k] else "off")
    from robotlab.robots import ben_double_patch as dbl
    if preset in dbl.PRESET_BASE:
        cp.add_section(dbl.SECTION)
        for k, v in dbl.config_items(preset):
            cp.set(dbl.SECTION, k, v)
    buf = io.StringIO()
    cp.write(buf)
    return buf.getvalue().replace("\r\n", "\n")


def config_hash(text: str, commit: str, carding: str = "ben", constraints: str = "none",
                stack: dict | None = None) -> str:
    """sha1 over the config text, BEN commit, carding token, constraints token and the
    software stack (dds3 build, TensorFlow/Keras/numpy versions, model file hashes): the
    robot's identity in every row. Two runs share a cfg only if all of these agree."""
    h = hashlib.sha1()
    parts = [text, commit, carding]
    if constraints != "none" or stack:
        parts.append(constraints)
    if stack:
        parts.append(json.dumps(stack, sort_keys=True, separators=(",", ":")))
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


# --------------------------------------------------------------------------
# the software stack: package versions and model files
# --------------------------------------------------------------------------

VERSION_PACKAGES = ("tensorflow", "keras", "numpy", "onnxruntime")
MODEL_SUFFIXES = (".keras", ".h5", ".onnx", ".bbsa", ".pb")


def package_versions() -> dict:
    """Versions of the packages that change BEN's numbers, read from package metadata so
    TensorFlow is not imported (Keras 3.7 silently changed the 2024 lead models' output)."""
    out = {"python": sys.version.split()[0]}
    try:
        import importlib.metadata as md
    except ImportError:  # pragma: no cover
        return out
    for p in VERSION_PACKAGES:
        try:
            out[p] = md.version(p)
        except Exception:
            out[p] = None
    return out


def model_files(home, text: str) -> dict:
    """{config value: absolute path} for every model or convention-card file the config
    names. BEN resolves them against its root (Models.from_conf), BBA cards there too."""
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    cp.read_string(text)
    out = {}
    for sec in cp.sections():
        if sec == "robotlab":
            continue
        for _, val in cp.items(sec):
            v = val.strip().strip("'\"")
            if not v.lower().endswith(MODEL_SUFFIXES) or "\n" in v:
                continue
            for base in (home, os.path.join(home, "src"), os.path.join(home, "bin")):
                p = os.path.normpath(os.path.join(base, v))
                if os.path.isfile(p):
                    out[v] = p
                    break
            else:
                out[v] = None
    return out


def _sha12(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def model_hashes(home, text: str, cache_dir=None) -> dict:
    """{config value: sha1[:12] of the file, or 'missing'}. Hashing BEN's ~350 MB of models
    takes about a second, so results are cached per (path, size, mtime) in cache_dir."""
    cache, cpath = {}, None
    if cache_dir:
        cpath = os.path.join(cache_dir, "model_hashes.json")
        try:
            with open(cpath, encoding="utf-8") as f:
                cache = json.load(f)
        except (OSError, ValueError):
            cache = {}
    out, changed = {}, False
    for name, path in sorted(model_files(home, text).items()):
        if path is None:
            out[name] = "missing"
            continue
        st = os.stat(path)
        key = f"{path}|{st.st_size}|{st.st_mtime_ns}"
        if key not in cache:
            cache[key] = _sha12(path)
            changed = True
        out[name] = cache[key]
    if cpath and changed:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            tmp = f"{cpath}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cache, f)
            os.replace(tmp, cpath)
        except OSError:
            pass
    return out


def write_config(directory, preset: str, text: str) -> str:
    """Write the effective config once (atomically; workers share it) and return its path.
    BEN's conf.load joins its own directory with the name, which keeps absolute paths."""
    os.makedirs(directory, exist_ok=True)
    name = f"ben_{preset}_{hashlib.sha1(text.encode()).hexdigest()[:10]}.conf"
    path = os.path.abspath(os.path.join(directory, name))
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            if f.read() == text:
                return path
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------
# native engines: probe in a subprocess, because a NativeAOT library that misses ICU
# or a newer glibc terminates the whole process instead of raising
# --------------------------------------------------------------------------

_PROBE = r'''
import ctypes, os, platform, sys
home, kind = sys.argv[1], sys.argv[2]
binf = os.path.join(home, "bin")
arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
if sys.platform == "win32":
    plat, bga, ep, dds, suitc = "windows", "BGADLL.dll", "EPBot.dll", "dds.dll", "SuitCLib.dll"
elif sys.platform == "darwin":
    plat, bga, ep, dds, suitc = "macos", "BGADLL.dylib", "libEPBot.dylib", "libdds.2.9.0.dylib", "libsuitc.dylib"
else:
    plat, bga, ep, dds, suitc = "linux", "BGADLL.so", "libEPBot.so", "libdds.so", "libsuitc.so"
V = ctypes.c_void_p
if kind == "dds3":
    try:
        import dds3
    except ImportError:
        sys.path.insert(0, os.path.join(binf, "dds3-" + {"windows": "win", "macos": "darwin"}.get(plat, plat)))
        import dds3
    dds3.SolverContext()
    import hashlib, json
    so = getattr(dds3._dds3, "__file__", "") or ""
    sha = hashlib.sha1(open(so, "rb").read()).hexdigest()[:12] if os.path.isfile(so) else None
    # initialize_static_memory is new in DDS 3.1; the 3.0.0 build is 7-13x slower
    print("dds3info " + json.dumps({"file": so, "sha1": sha,
          "static_memory": hasattr(dds3, "initialize_static_memory")}))
elif kind == "bba":
    lib = ctypes.CDLL(os.path.join(binf, "BBA", plat, arch, ep))
    lib.epbot_create.restype = V
    lib.epbot_version.argtypes = [V]
    lib.epbot_destroy.argtypes = [V]
    h = lib.epbot_create()
    lib.epbot_version(h)
    lib.epbot_destroy(h)
elif kind == "pimc":
    d = os.path.join(binf, "BGA", plat, arch)
    if sys.platform == "win32":
        os.add_dll_directory(d)
        os.add_dll_directory(binf)
    for cand in (os.path.join(d, dds), os.path.join(binf, dds)):
        if os.path.isfile(cand):
            ctypes.CDLL(cand)
            break
    lib = ctypes.CDLL(os.path.join(d, bga))
    lib.bga_pimc_create_default.restype = V
    lib.bga_pimc_destroy.argtypes = [V]
    lib.bga_pimc_destroy(lib.bga_pimc_create_default())
elif kind == "suitc":
    ctypes.CDLL(os.path.join(binf, suitc))
print("ok")
'''

NATIVE_KINDS = ("dds3", "bba", "pimc", "suitc")


def probe_native(home, timeout: float = 60.0, cache_dir=None) -> dict:
    """{'dds3': bool, 'bba': bool, 'pimc': bool, 'suitc': bool, 'detail': {...}} for this
    python. Cached per run directory: probing costs a few subprocess starts."""
    cache = None
    if cache_dir:
        key = hashlib.sha1(f"{home}|{sys.executable}|{sys.platform}|{ben_commit(home)}".encode()).hexdigest()[:10]
        cache = os.path.join(cache_dir, f"native_{key}.json")
        try:
            with open(cache, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    out, detail = {}, {}
    for kind in NATIVE_KINDS:
        try:
            r = subprocess.run([sys.executable, "-c", _PROBE, str(home), kind], capture_output=True,
                               text=True, timeout=timeout, env={**os.environ, **THREAD_ENV})
            ok = r.returncode == 0 and r.stdout.strip().endswith("ok")
            msg = "" if ok else (r.stderr.strip().splitlines() or [f"exit {r.returncode}"])[-1]
            for line in r.stdout.splitlines():
                if line.startswith("dds3info "):
                    try:
                        out["dds3_build"] = json.loads(line[len("dds3info "):])
                    except ValueError:
                        pass
        except (OSError, subprocess.SubprocessError) as ex:
            ok, msg = False, f"{type(ex).__name__}: {ex}"
        out[kind] = ok
        detail[kind] = msg[:300]
    out["detail"] = detail
    out["glibc"] = glibc_version()
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{cache}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f)
        os.replace(tmp, cache)
    return out


# --------------------------------------------------------------------------
# the robot identity of a run
# --------------------------------------------------------------------------

class RobotConfig:
    """Effective config file, its hash and the settings behind it, for one worker."""

    def __init__(self, home, preset, *, out_dir, onnx="none", onednn=False, carding="ben",
                 constraints="none", native=None, probe=True, stack=True):
        self.home = home
        self.preset = preset
        # true/false in a job file mean all/none; any other unknown value is an error
        # (raised by config_text below), never silently TensorFlow
        self.onnx = "all" if onnx is True else "none" if onnx in (False, None) else onnx
        self.onednn = bool(onednn)
        if native is None and probe:
            native = probe_native(home, cache_dir=out_dir)
        self.native = native or {}
        if self.native and self.native.get("dds3") is False:
            raise BenError("BEN's dds3 extension does not load here: "
                           + self.native.get("detail", {}).get("dds3", "?")
                           + " (dds3 is built for Python 3.12)")
        check_dds3_build(self.native.get("dds3_build"))
        flags = {k: v for k, v in self.native.items() if k in NATIVE_KINDS}
        self.text = config_text(home, preset, onnx=self.onnx, onednn=self.onednn, native=flags)
        self.path = write_config(out_dir, preset, self.text)
        self.commit = ben_commit(home)
        self.carding = carding
        self.constraints = constraints
        # the software stack behind the numbers; stack=False keeps the old hash (tests)
        self.stack = {}
        if stack:
            build = self.native.get("dds3_build") or {}
            self.stack = {"packages": package_versions(), "dds3": build.get("sha1"),
                          "models": model_hashes(home, self.text, cache_dir=out_dir)}
        self.hash = config_hash(self.text, self.commit, carding, constraints, self.stack or None)
        self.identity_path = None
        if stack:
            self.identity_path = write_identity(out_dir, self.identity())

    def identity(self) -> dict:
        """Everything the cfg hash covers, readable: for the run manifest and for telling two
        cfgs apart. Written next to the config as robot_<cfg[:12]>.json."""
        return {"cfg": self.hash, "preset": self.preset, "onnx": self.onnx, "onednn": self.onednn,
                "ben_home": self.home, "ben_commit": self.commit,
                "config": os.path.basename(self.path), "carding": self.carding,
                "constraints": self.constraints,
                "native": {k: self.native.get(k) for k in NATIVE_KINDS if k in self.native},
                "dds3_build": self.native.get("dds3_build"), **self.stack}


DDS30_OVERRIDE = "ROBOTLAB_ALLOW_DDS30"


def check_dds3_build(build: dict | None) -> None:
    """Refuse BEN's dds3 when it is the DDS 3.0.0 build (no initialize_static_memory): it is
    7-13x slower than 3.1 and 2.9 (community research G14/G15). ROBOTLAB_ALLOW_DDS30=1 turns
    the refusal into a warning."""
    if not build or build.get("static_memory") is not False:
        return
    msg = (f"BEN's dds3 ({build.get('file')}) has no initialize_static_memory: it is the DDS 3.0.0 "
           f"build, 7-13x slower than 3.1. Rebuild dds3 from DDS 3.1 (docs/BEN_INTEGRATION.md section 7)")
    if os.environ.get(DDS30_OVERRIDE, "").strip() in ("1", "true", "yes"):
        print(f"warning: {msg}; running anyway ({DDS30_OVERRIDE})", file=sys.stderr, flush=True)
        return
    raise BenError(msg + f", or set {DDS30_OVERRIDE}=1 to run with it anyway")


def write_identity(directory, ident: dict) -> str | None:
    """robot_<cfg[:12]>.json next to the effective config (atomic; every worker of a run
    writes the same content)."""
    try:
        os.makedirs(directory, exist_ok=True)
        path = os.path.abspath(os.path.join(directory, f"robot_{ident['cfg'][:12]}.json"))
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(ident, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
        return path
    except OSError:
        return None


# --------------------------------------------------------------------------
# importing BEN
# --------------------------------------------------------------------------

class BenExit(RuntimeError):
    """BEN called sys.exit. It does that after print()ing why (a missing BBA convention card,
    a model or DLL that does not load), so the message comes along; never deal-specific."""


class _Tail(io.StringIO):
    """stdout sink that keeps only the last `keep` characters."""

    def __init__(self, keep: int):
        super().__init__()
        self.keep = keep

    def write(self, s):
        n = super().write(s)
        if self.tell() > 4 * self.keep:
            tail = self.getvalue()[-self.keep:]
            self.seek(0)
            self.truncate()
            super().write(tail)
        return n


@contextlib.contextmanager
def quiet(keep: int = 4000):
    """Keep BEN's print() chatter (game.py prints every trick) out of the worker's output,
    but hold its tail: BEN reports fatal problems with print() + sys.exit(1), and the
    runner discards a worker's stdout, so that text would otherwise be lost."""
    buf = _Tail(keep)
    try:
        with contextlib.redirect_stdout(buf):
            yield
    except SystemExit as ex:
        text = buf.getvalue().strip()
        raise BenExit(f"BEN exited with {ex.code}: {text[-800:] or 'no message'}") from None
    except BaseException:
        text = buf.getvalue().strip()
        if text:
            sys.stderr.write("[BEN output before the error]\n" + text[-2000:] + "\n")
        raise


class Ben:
    """A loaded BEN: models, sampler and DD solver, plus the modules the workers call."""

    def __init__(self, home, rc: RobotConfig, mods: dict, models, sampler, dds, conf):
        self.home = home
        self.rc = rc
        self.cfg = rc.hash
        self.models = models
        self.sampler = sampler
        self.dds = dds
        self.conf = conf
        for k, v in mods.items():
            setattr(self, k, v)

    def bot_bid(self, vul, hand: str, seat: int, dealer: int):
        with quiet():  # with BBA on, BotBid loads EPBot and its convention cards here
            return self.botbidder.BotBid([bool(vul[0]), bool(vul[1])], hand, self.models, self.sampler,
                                         seat, dealer, self.dds, False, False)

    def bot_lead(self, vul, hand: str, seat: int, dealer: int):
        with quiet():
            return self.botopeninglead.BotLead([bool(vul[0]), bool(vul[1])], hand, self.models,
                                               self.sampler, seat, dealer, self.dds, False)

    def driver(self, channel):
        with quiet():
            d = self.game.Driver(self.models, self.human.ConsoleFactory(), self.sampler, None, self.dds, False)
        d.channel = channel
        d.human = [False, False, False, False]
        d.bid_responses = []
        d.card_responses = []
        return d


# How often the play sampler found no layout and was retried (sampler_fallback), per
# process; the play worker writes the increase per row as 'fallbacks'.
FALLBACKS = {"more_boards": 0, "no_lead_check": 0}


def install_sampler_fallback(sample_cls) -> None:
    """BEN's play sampler asserts when no sampled layout survives its checks ('No samples
    after opening lead' / 'after checking bidding'), which kills the whole board. Retry the
    same card with ten times the boards (at least 5000, BEN's default), then without the
    opening-lead check; only then let the board fail.

    Stage A blamed BEN's lead network for the 'No samples after opening lead' crashes. The
    cause was the carding patch's own lead scores: when every layout scored exactly the 0.05
    floor, BEN's halved threshold stopped at 0.05 and numpy 2 compares in float32, so no
    layout was strictly above it. The carding patch now passes scores relative to the best
    layout, nudged off BEN's threshold grid, and oversamples before relaxing
    (docs/notes/carding_behaviour.md); its validation saw this fallback fire on none of 522
    plays. It stays as a safety net for layouts BEN's own checks cannot place, and every use
    is counted in FALLBACKS (the play rows' 'fallbacks'). Patched on the class, so the
    carding patch, which wraps init_rollout_states again after load, composes with it.
    Idempotent."""
    orig = sample_cls.__dict__["init_rollout_states"]
    if getattr(orig, "_robotlab_fallback", False):
        return

    def no_samples(ex) -> bool:
        return "No samples" in str(ex)

    def init_rollout_states(self, *args, **kw):
        try:
            return orig(self, *args, **kw)
        except AssertionError as ex:
            if not no_samples(ex):
                raise
        old = (self.sample_boards_for_play, getattr(self, "lead_accept_threshold", 0))
        try:
            self.sample_boards_for_play = max(10 * old[0], 5000)
            FALLBACKS["more_boards"] += 1
            try:
                return orig(self, *args, **kw)
            except AssertionError as ex:
                if not no_samples(ex) or not old[1]:
                    raise
            self.lead_accept_threshold = 0
            FALLBACKS["no_lead_check"] += 1
            return orig(self, *args, **kw)
        finally:
            self.sample_boards_for_play = old[0]
            if hasattr(self, "lead_accept_threshold"):
                self.lead_accept_threshold = old[1]

    init_rollout_states._robotlab_fallback = True
    init_rollout_states.__wrapped__ = orig
    sample_cls.init_rollout_states = init_rollout_states


def load(rc: RobotConfig) -> Ben:
    """Import BEN from rc.home and build the robot. Call once per process; the runner
    recycles the process because BEN's memory only grows during play."""
    home = rc.home
    src = os.path.join(home, "src")
    thread_env(rc.onednn)
    os.environ["BEN_HOME"] = home
    # relative entries ('' for python -m) would point into BEN after the chdir below, and
    # robotlab modules imported later (the carding patch) must still resolve
    sys.path[:] = [os.path.abspath(p) if p else os.getcwd() for p in sys.path]
    if src not in sys.path:
        sys.path.insert(0, src)
    os.chdir(src)  # BEN appends training.ben / suitc.txt to the cwd; its own scripts run here
    import logging
    import warnings
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    with quiet():
        import tensorflow as tf  # first, so our oneDNN and thread settings are the ones TF sees
        try:
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:
            pass
        try:
            import absl.logging
            absl.logging.set_verbosity(absl.logging.FATAL)
        except ImportError:
            pass
        import conf as ben_conf
        from nn.models_tf2 import Models
        import botbidder
        import botopeninglead
        import game
        import human
        from sample import Sample
        from ddsolver.ddsolver import DDSolver
        from bidding import bidding
        C = ben_conf.load(rc.path)
        models = Models.from_conf(C, home)
        if sys.platform != "win32":
            models.ace_use_declaring = False
            models.ace_use_defending = False
        install_sampler_fallback(Sample)
        sampler = Sample.from_conf(C, False)
        dds = DDSolver(max_threads=1)
        try:
            tf_threads = (tf.config.threading.get_intra_op_parallelism_threads(),
                          tf.config.threading.get_inter_op_parallelism_threads())
        except Exception:
            tf_threads = None
    mods = dict(tf=tf, ben_conf=ben_conf, botbidder=botbidder, botopeninglead=botopeninglead,
                game=game, human=human, bidding=bidding)
    ben = Ben(home, rc, mods, models, sampler, dds, C)
    ben.tf_threads = tf_threads
    # the doubling presets: the patch goes in wherever BEN is loaded with them, since their cfg says so; a plain
    # preset runs BEN alone, even after a doubling preset patched the shared BotBid class earlier in this process
    from robotlab.robots import ben_double_patch as dbl
    ben.double_patch = dbl.for_preset(rc.preset, {"botbidder": botbidder})
    return ben


# --------------------------------------------------------------------------
# command line: info / selftest (used by scripts/install_ben_wsl.sh)
# --------------------------------------------------------------------------

def _info(home) -> dict:
    return {
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "executable": sys.executable,
        "platform": sys.platform,
        "glibc": glibc_version(),
        "ben_home": home,
        "ben_commit": ben_commit(home),
        "reference_commit": ben_commit(home) == BEN_REFERENCE_COMMIT,
        "native": probe_native(home),
    }


def _selftest(home, preset, out_dir) -> int:
    """Load BEN, bid one deal with four robots, play one trick of 1NT-3NT. Exit 0 if fine."""
    from robotlab.robots import bid_worker, play_worker
    if sys.version_info[:2] != (3, 12):
        print(f"warning: BEN's dds3 extension is built for Python 3.12, this is {sys.version.split()[0]}")
    t0 = time.time()
    rc = RobotConfig(home, preset, out_dir=out_dir)
    print(f"config {rc.path}\nhash {rc.hash}\nnative {json.dumps({k: rc.native.get(k) for k in NATIVE_KINDS})}")
    ben = load(rc)
    print(f"loaded BEN in {time.time() - t0:.1f} s, rss {rss_mb()} MB, private {uss_mb()} MB, "
          f"{thread_count()} threads, TF intra/inter-op {ben.tf_threads}")
    c0, w0 = cpu_sec(), time.time()
    hands = ["AKQ2.K32.A32.K32", "JT9.QJT9.KQJ.QJT", "8765.A87.T98.A98", "43.654.7654.7654"]
    t1 = time.time()
    auction = bid_worker.complete_auction(0, [], bid_worker.ben_robot(ben, hands, 0, (False, False)))
    print(f"bidding: {' '.join(auction)} ({time.time() - t1:.1f} s)")
    deal = ["AK2.KQ2.AJ32.K32", "QJT9.A98.T98.A98", "543.JT3.KQ4.QJT4", "876.7654.765.765"]
    t2 = time.time()
    player = play_worker.BenPlayer(ben)
    # North opens 1NT (dealer N), East leads the SQ from QJT9
    cards = player.play(deal, 0, (False, False), ["1N", "PASS", "3N", "PASS", "PASS", "PASS"],
                        card_code("SQ"), 1)
    print("trick 1: " + " ".join(f"{SEATS[s]}:{card_name(c)}({r})" for s, c, r in cards)
          + f" ({time.time() - t2:.1f} s), rss {rss_mb()} MB")
    print(f"cores used while bidding and playing: {(cpu_sec() - c0) / max(1e-9, time.time() - w0):.2f}")
    ok = len(cards) == 4 and auction and bid_worker.auction_over(auction)
    print("selftest " + ("ok" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m robotlab.robots.ben_env")
    ap.add_argument("command", choices=("info", "selftest"))
    ap.add_argument("--ben", default=None, help="BEN checkout (default: ROBOTLAB_BEN_HOME, ~/ben)")
    ap.add_argument("--preset", default="naive", choices=PRESETS)
    ap.add_argument("--out", default=None, help="where the effective config goes (default: a temp dir)")
    a = ap.parse_args(argv)
    try:
        home = find_ben(a.ben)
    except BenError as ex:
        print(ex, file=sys.stderr)
        return 2
    if a.command == "info":
        print(json.dumps(_info(home), indent=2))
        return 0
    import tempfile
    out = local_path(a.out) if a.out else tempfile.mkdtemp(prefix="robotlab-selftest-")
    return _selftest(home, a.preset, out)


if __name__ == "__main__":
    sys.exit(main())
