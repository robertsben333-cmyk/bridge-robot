"""Double dummy met de solver van Xue Hong (github.com/macroxue/bridge-solver, MIT/Apache-2.0), via ctypes.

Dezelfde uitkomsten als DDS 2.9 (getoetst op posities midden in een slag en op hele slagentabellen), per kern ongeveer
drie keer zo snel. rdd/dds.py gebruikt deze solver als hij er is; anders, of met RDD_SOLVER=dds, rekent DDS.
De bibliotheek (rdd/data/msolver, gebouwd uit rdd/_vendor/macroxue met build.sh; Linux met -fno-gnu-unique, anders delen de
kopieën hun template-statics) heeft één toestand: voor parallel
rekenen laadt deze module een kopie per kern en rekent elke thread met zijn eigen kopie (ctypes laat de GIL los).
Twee builds: v3 (AVX2/BMI2, processors vanaf ongeveer 2013) en v2 (SSE4.2), gekozen naar wat de processor kan.
"""
import ctypes, os, shutil, sys, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEATS = 'NESW'; SUITS = 'SHDC'; RANKS = 'AKQJT98765432'; STRAINS = 'SHDCN'
MS_SEAT = {'W': 0, 'N': 1, 'E': 2, 'S': 3}
HERE = Path(__file__).resolve().parent
CHUNK = int(os.environ.get('RDD_MSOLVER_CHUNK', 48))                     # posities per taak voor een thread
STACK = 64 * 1024 * 1024        # stapelgrootte van de rekenthreads (Windows geeft standaard 1 à 2 MB)


def _cpu_level():
    try:
        if sys.platform == 'win32':
            k = ctypes.windll.kernel32
            return 3 if k.IsProcessorFeaturePresent(40) else 2          # PF_AVX2_INSTRUCTIONS_AVAILABLE
        flags = ''
        with open('/proc/cpuinfo') as f:
            for ln in f:
                if ln.startswith('flags'):
                    flags = ln; break
        return 3 if (' avx2' in flags and ' bmi2' in flags) else 2
    except Exception:
        return 2


def find_lib():
    p = os.environ.get('RDD_MSOLVER')
    if p and Path(p).is_file():
        return p
    d = HERE / 'data' / 'msolver'
    lv = _cpu_level()
    names = (['rdd_msolver_v3.dll', 'rdd_msolver_v2.dll'] if sys.platform == 'win32' else
             ['librdd_msolver_v3.so', 'librdd_msolver_v2.so'])
    if lv < 3:
        names = names[1:]
    for n in names:
        if (d / n).is_file():
            return str(d / n)
    return None


def _cid(c):
    return SUITS.index(c[0]) * 13 + RANKS.index(c[1])


def _cname(i):
    return SUITS[i // 13] + RANKS[i % 13]


def _hand(cards):
    cs = set(cards)
    return ' '.join(''.join(r for r in RANKS if s + r in cs) or '-' for s in SUITS)


class _Lib:
    def __init__(self, path):
        L = self.L = ctypes.CDLL(path)
        ip = ctypes.POINTER(ctypes.c_int)
        L.rs_values.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ip, ctypes.c_int, ip, ip, ctypes.c_int]
        L.rs_best.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ip, ctypes.c_int]
        L.rs_table.argtypes = [ctypes.c_char_p, ip]
        self.oc = (ctypes.c_int * 52)(); self.on = (ctypes.c_int * 52)(); self.tab = (ctypes.c_int * 20)()
        self.pl = (ctypes.c_int * 4)()

    def position(self, p, solutions):
        """p zoals dds.solve. {kaart: slagen voor de kant aan zet vanaf nu (lopende slag inbegrepen)}."""
        rem = {s: list(p['remain'][s]) for s in SEATS}; tr = list(p.get('trick') or [])
        f = SEATS.index(p['first'])
        for k, c in enumerate(tr):
            rem[SEATS[(f + k) % 4]].append(c)
        nt = len(rem['N'])
        if any(len(rem[s]) != nt for s in SEATS) or nt == 0 or len(tr) > 3:
            raise ValueError('ongeldige positie')
        mover = SEATS[(f + len(tr)) % 4]
        if nt == 1:                                     # laatste slag: uitspelen
            c = rem[mover][0]; full = tr + [c] + [rem[SEATS[(f + k) % 4]][0] for k in range(len(tr) + 1, 4)]
            win = _winner(full, f, p['strain'])
            return {c: int((win in 'NS') == (mover in 'NS'))}
        deal = '|'.join(_hand(rem[s]) for s in 'WNES').encode()
        for k, c in enumerate(tr):
            self.pl[k] = _cid(c)
        trump = STRAINS.index(p['strain']); lead = MS_SEAT[p['first']]
        if solutions == 1:
            ns = self.L.rs_best(deal, trump, lead, self.pl, len(tr))
            if ns < 0:
                raise RuntimeError('rs_best gaf een fout')
            return {'*': ns if mover in 'NS' else nt - ns}
        n = self.L.rs_values(deal, trump, lead, self.pl, len(tr), self.oc, self.on, 52)
        if n <= 0:
            raise RuntimeError('rs_values gaf een fout')
        res = {_cname(self.oc[i]): (self.on[i] if mover in 'NS' else nt - self.on[i]) for i in range(n)}
        if solutions == 2:
            b = max(res.values()); res = {c: v for c, v in res.items() if v == b}
        return res

    def table(self, hands):
        deal = '|'.join(' '.join(x or '-' for x in hands[s].split('.')) for s in 'WNES').encode()
        if self.L.rs_table(deal, self.tab) != 0:
            raise RuntimeError('rs_table gaf een fout')
        out = {}
        for t, st in enumerate(STRAINS):
            out[st] = {}
            for dec in SEATS:
                lead = SEATS[(SEATS.index(dec) + 1) % 4]; ns = self.tab[t * 4 + MS_SEAT[lead]]
                out[st][dec] = ns if dec in 'NS' else 13 - ns
        return out


def _winner(trick, f, strain):
    best = 0
    for k in range(1, 4):
        c, b = trick[k], trick[best]
        if (c[0] == b[0] and RANKS.index(c[1]) < RANKS.index(b[1])) or (c[0] == strain and b[0] != strain):
            best = k
    return SEATS[(f + best) % 4]


def _copies_dir(path):
    """Vaste map voor de kopieën van de bibliotheek (één per thread; de solver houdt globale toestand bij), per versie:
    %TEMP%/rdd_msolver/<naam>_<grootte>_<tijd>. Elke start gebruikt dezelfde kopieën opnieuw, dus de map groeit niet
    met het aantal keren dat de app draait. Mappen van andere versies, en de losse rdd_msolver_*-mappen van vroeger,
    gaan weg zodra niets ze meer gebruikt (op Windows blijft een geladen DLL staan tot zijn programma stopt)."""
    root = os.path.join(tempfile.gettempdir(), 'rdd_msolver')
    st = os.stat(path); tag = f'{Path(path).stem}_{st.st_size}_{int(st.st_mtime)}'
    old = [os.path.join(tempfile.gettempdir(), d) for d in os.listdir(tempfile.gettempdir()) if d.startswith('rdd_msolver_')]
    if os.path.isdir(root):
        old += [os.path.join(root, d) for d in os.listdir(root) if d != tag]
    for d in old:
        shutil.rmtree(d, ignore_errors=True)
    d = os.path.join(root, tag); os.makedirs(d, exist_ok=True)
    return d


def _copy(path, d, k):
    """Kopie k van de bibliotheek in d; een bestaande kopie met dezelfde grootte wordt hergebruikt (ook als een andere
    instantie van de app hem geladen heeft: elk programma krijgt zijn eigen geheugen)."""
    ext = Path(path).suffix; q = os.path.join(d, f'msolver_{k}{ext}')
    if os.path.isfile(q) and os.path.getsize(q) == os.path.getsize(path):
        return q
    try:
        tmp = f'{q}.{os.getpid()}.tmp'; shutil.copyfile(path, tmp); os.replace(tmp, q)
    except OSError:                                    # in gebruik met een andere inhoud: een eigen naam voor dit programma
        q = os.path.join(d, f'msolver_{k}_{os.getpid()}{ext}'); shutil.copyfile(path, q)
    return q


class Pool:
    def __init__(self, path, threads):
        self.path = path; libs = [_Lib(path)]
        if threads > 1:
            d = _copies_dir(path)
            for k in range(1, threads):
                libs.append(_Lib(_copy(path, d, k)))
        self.libs = libs; self.free = list(libs); self.cv = threading.Condition()
        # altijd rekenthreads, ook met één kern: de solver rekent nooit op de stapel van de aanroeper (zie bigstack.py)
        self.ex = ThreadPoolExecutor(max_workers=len(libs), thread_name_prefix='msolver')

    def _take(self):
        with self.cv:
            while not self.free:
                self.cv.wait()
            return self.free.pop()

    def _give(self, lib):
        with self.cv:
            self.free.append(lib); self.cv.notify()

    def _run(self, fn, items):
        lib = self._take()
        try:
            return [fn(lib, x) for x in items]
        finally:
            self._give(lib)

    def map(self, fn, items, report=None):
        """fn(lib, item) over items, parallel in stukken. report(gedaan) na elk stuk (mag een uitzondering geven)."""
        if not items:
            return []
        from . import bigstack
        if len(items) <= CHUNK:
            parts = [items]
        else:
            size = max(4, min(CHUNK, -(-len(items) // (4 * len(self.libs)))))
            parts = [items[a:a + size] for a in range(0, len(items), size)]
        with bigstack.stack(STACK):                       # nieuwe threads: ruim genoeg voor de diepe zoektocht
            futs = [self.ex.submit(self._run, fn, p) for p in parts]
        out = []; done = 0
        try:
            for f, p in zip(futs, parts):
                out += f.result(); done += len(p)
                if report: report(done)
        except BaseException:
            for f in futs:
                f.cancel()
            raise
        return out


_pool = None; _pool_lock = threading.Lock(); _failed = None
SELFTEST = (dict(remain={'S': ['SK', 'S5', 'S7', 'C8', 'CK', 'DJ', 'C7'], 'N': ['CT', 'C6', 'D9', 'C9', 'S6', 'C5'],
                         'E': ['C3', 'CA', 'S9', 'S8', 'S3', 'S4'], 'W': ['C4', 'D4', 'D5', 'D2', 'ST', 'CJ', 'C2']},
                 strain='N', first='N', trick=['SJ', 'SA']), {'S5': 2, 'S7': 2, 'SK': 1})


def pool():
    """De gedeelde pool, of None als de solver er niet is (of niet door de zelftest komt)."""
    global _pool, _failed
    if _pool is not None or _failed is not None:
        return _pool
    with _pool_lock:
        if _pool is None and _failed is None:
            try:
                path = find_lib()
                if not path:
                    raise FileNotFoundError('geen msolver-bibliotheek in rdd/data/msolver')
                n = int(os.environ.get('RDD_MSOLVER_THREADS') or os.cpu_count() or 1)
                p = Pool(path, max(1, min(n, 64)))
                if p.map(lambda lib, x: lib.position(x, 3), [SELFTEST[0]])[0] != SELFTEST[1]:
                    raise RuntimeError('zelftest mislukt')
                _pool = p
            except Exception as e:
                _failed = f'{type(e).__name__}: {e}'
    return _pool




def status():
    p = pool()
    return dict(solver='macroxue' if p else 'dds', library=p.path if p else None, threads=len(p.libs) if p else 0,
                error=_failed)


def solve(positions, solutions=3, report=None):
    p = pool()
    return p.map(lambda lib, x: lib.position(x, solutions), positions, report)


def tables(deals, report=None):
    p = pool()
    return p.map(lambda lib, h: lib.table(h), deals, report)
