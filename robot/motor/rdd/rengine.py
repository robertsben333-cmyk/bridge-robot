"""De zoekmotor van Technisch afspelen in Rust (rdd/_vendor/rdd_engine), via ctypes. technisch.Search gebruikt hem
als hij er is; anders, of met RDD_ENGINE=python, zoekt de Python-code in technisch.py. Beide geven dezelfde fronten en
strategieën (tests/test_rengine.py). De Rust-motor rekent double dummy met de solver van Xue Hong, parallel over de
verdelingen, en de kleurlijnen aan de bladeren met een port van suitsolver8/suitlayout8.
"""
import ctypes, json, os, sys
from pathlib import Path
from . import progress

HERE = Path(__file__).resolve().parent
SEATS = 'NESW'; SUITS = 'SHDC'; RANKS = 'AKQJT98765432'; STRAINS = 'SHDCN'
DEFENCE = {'random': 0, 'adv_opt': 1, 'adv_all': 2}
_lib = None; _failed = None


def find_lib():
    p = os.environ.get('RDD_ENGINE_LIB')
    if p and Path(p).is_file():
        return p
    from .msolver import _cpu_level
    d = HERE / 'data' / 'engine'
    names = (['rdd_engine_v3.dll', 'rdd_engine_v2.dll'] if sys.platform == 'win32' else ['librdd_engine_v3.so', 'librdd_engine_v2.so'])
    if _cpu_level() < 3:
        names = names[1:]
    for n in names:
        if (d / n).is_file():
            return str(d / n)
    return None


MEM_GB = float(os.environ.get('RDD_ENGINE_MEM_GB') or 1.0)
MEM_ASKED = MEM_GB             # het gevraagde budget; MEM_GB kan lager zijn als de computer niet zoveel vrij heeft


def ram():
    """(totaal, beschikbaar) fysiek geheugen van deze computer in bytes, of (None, None)."""
    try:
        if sys.platform == 'win32':
            class MS(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong)] + \
                           [(f, ctypes.c_ulonglong) for f in ('total', 'avail', 'tpage', 'apage', 'tvirt', 'avirt', 'aext')]
            m = MS(); m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return int(m.total), int(m.avail)
        else:
            kv = {}
            with open('/proc/meminfo') as f:
                for ln in f:
                    k, v = ln.split(':', 1); kv[k] = int(v.split()[0]) * 1024
            return kv['MemTotal'], kv.get('MemAvailable', kv.get('MemFree'))
    except Exception:
        pass
    return None, None


def set_mem(gb):
    """Geheugenbudget van de motor in GB. De C++-solver krijgt hoogstens een kwart, het Rust-deel driekwart; boven drie
    achtste maakt de motor zijn caches leeg (trager, zelfde uitkomst) en boven driekwart stopt hij met de laatste
    volledige uitkomst. Geldt voor de volgende zoektocht.
    Nooit meer dan de computer kan geven: hoogstens de helft van het fysieke geheugen en driekwart van wat nu vrij is
    (plus wat de motor zelf al vasthoudt). Anders kan een geheugenaanvraag mislukken, en dan stopt het programma
    zonder melding."""
    global MEM_GB, MEM_ASKED
    if gb:
        MEM_ASKED = max(0.25, float(gb))
    want = MEM_ASKED * (1 << 30)
    total, avail = ram()
    if total:
        held = _lib.te_live() if _lib is not None else 0
        want = min(want, 0.5 * total, 0.75 * (avail + held))
    MEM_GB = round(max(0.25, want / (1 << 30)), 2)
    if _lib is not None:
        _lib.te_set_mem_max(int(MEM_GB * (1 << 30)))
    return MEM_GB


def lib():
    """De bibliotheek, of None (niet gevonden, uitgezet met RDD_ENGINE=python, of laden mislukt)."""
    global _lib, _failed
    if os.environ.get('RDD_ENGINE', '').lower() == 'python':
        return None
    if _lib is None and _failed is None:
        try:
            path = find_lib()
            if not path:
                raise FileNotFoundError('geen rdd_engine in rdd/data/engine')
            L = ctypes.CDLL(path)
            vp, u64p = ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)
            L.te_new.restype = vp
            L.te_new.argtypes = [ctypes.c_size_t, u64p, u64p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_int32, ctypes.c_uint8,
                                 ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
                                 ctypes.c_uint16, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_int32, ctypes.c_uint32,
                                 ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
            L.te_free.argtypes = [vp]; L.te_inherit.argtypes = [vp, vp]
            L.te_search.argtypes = [vp, ctypes.c_uint8, ctypes.c_int32, ctypes.c_double]; L.te_search.restype = ctypes.c_int32
            L.te_words.argtypes = [vp]; L.te_words.restype = ctypes.c_size_t
            L.te_front_bits.argtypes = [vp, ctypes.c_size_t, u64p]
            L.te_front_json.argtypes = [vp, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]; L.te_front_json.restype = ctypes.c_size_t
            L.te_stats.argtypes = [vp, u64p]
            L.te_strat_root.argtypes = [vp, ctypes.c_size_t]; L.te_strat_root.restype = ctypes.c_uint32
            L.te_strat_node.argtypes = [vp, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]; L.te_strat_node.restype = ctypes.c_size_t
            L.te_set_mem_max.argtypes = [ctypes.c_uint64]; L.te_live.restype = ctypes.c_uint64
            L.te_set_mem_max(int(MEM_GB * (1 << 30)))
            if L.te_version() != 1:
                raise RuntimeError('verkeerde versie van rdd_engine')
            _lib = L; progress.on_cancel(L.te_cancel_all)
        except Exception as e:
            _failed = f'{type(e).__name__}: {e}'
    return _lib


def status():
    return dict(engine='rust' if lib() else 'python', error=_failed)


def _cid(c):
    return SUITS.index(c[0]) * 13 + RANKS.index(c[1])


def _mask(cards):
    m = 0
    for c in cards:
        m |= 1 << _cid(c)
    return m


def _conv(nodes):
    """Knopenlijst van de motor (gedeelde deelbomen één keer, de wortel als laatste) -> strategie als tuples."""
    objs = []
    for x in nodes:
        k = x[0]
        if k == 'speel':
            objs.append(('speel', x[1], objs[x[2]], x[3]))
        elif k == 'verdediging':
            objs.append(('verdediging', {c: objs[i] for c, i in x[1]}))
        else:
            objs.append((k,))
    return objs[-1]


class _Speel(tuple):
    """('speel', kaart, vervolg, k) waarvan het vervolg pas bij gebruik uit de motor komt."""
    def __new__(cls, mot, card, h, k):
        t = super().__new__(cls, ('speel', card, h, k)); t._m = mot
        return t

    def __getitem__(self, i):
        v = tuple.__getitem__(self, i)
        return self._m.node(v) if i in (2, -2) else v


class _Verd(dict):
    """Verdediging: kaart -> vervolg, elk vervolg pas bij gebruik uit de motor."""
    def __init__(self, mot, pairs):
        super().__init__(pairs); self._m = mot

    def __getitem__(self, c):
        return self._m.node(dict.__getitem__(self, c))

    def get(self, c, d=None):
        return self[c] if c in self else d

    def items(self):
        return [(c, self[c]) for c in self]

    def values(self):
        return [self[c] for c in self]


class Motor:
    """Een Rust-motor voor een technisch.Search (dezelfde verdelingen, dezelfde instellingen)."""

    def __init__(self, S, prev=None):
        from . import technisch as T
        L = self.L = lib()
        n = S.n; ws = (ctypes.c_uint64 * (4 * n))()
        for i, w in enumerate(S.worlds):
            for s, cards in w.items():
                ws[4 * i + SEATS.index(s)] = _mask(cards)
        kn = (ctypes.c_uint64 * 4)()
        for s, cards in S.root.known.items():
            kn[SEATS.index(s)] = _mask(cards)
        st = S.root; tr = (ctypes.c_uint8 * 4)(*[_cid(c) for c in st.trick])
        voids = 0
        for s, su in getattr(st, 'voids', frozenset()):
            voids |= 1 << (SEATS.index(s) * 4 + SUITS.index(su))
        opts = (1 if T.OPT['tt'] else 0) | (2 if T.OPT['skip'] else 0) | (4 if T.OPT['alpha'] else 0) | (8 if getattr(S, 'keep_all', False) else 0)
        threads = int(os.environ.get('RDD_ENGINE_THREADS') or os.cpu_count() or 1)
        self.h = L.te_new(n, ws, kn, SEATS.index(S.dec), STRAINS.index(S.strain), S.need, SEATS.index(st.leader), tr, len(st.trick),
                          st.won, st.ntr, _mask(st.gone), voids, SEATS.index(st.mover), DEFENCE[S.defence_mode],
                          1 if S.leaf_mode == 'sd' else 0, T.ADV_TRICKS, opts, T.FRONT_MAX, T.TT_MAX, threads)
        if not self.h:
            raise RuntimeError('rdd_engine: te_new mislukt')
        if prev is not None and getattr(prev, 'h', None):
            L.te_inherit(self.h, prev.h)
        self.words = L.te_words(self.h)

    def __del__(self):
        h = getattr(self, 'h', None)
        if h:
            self.L.te_free(h); self.h = None

    def vergeet(self):
        """Laat de gelezen knopen los. Zij verwijzen naar de motor en de motor naar hen: zolang die kring bestaat, komt het
        geheugen van de motor pas vrij als Python toevallig opruimt. Strategieën die nog ergens in gebruik zijn, blijven
        werken (ze lezen hun knopen opnieuw)."""
        self.__dict__.pop('_memo', None)

    def search(self, card, M, seconds):
        """Front na kaart `card` aan de wortel: lijst van (verzameling stukjes als int, strategie). seconds < 0: geen grens."""
        from .technisch import OutOfTime
        from . import bigstack
        # op een eigen thread met ruime stapel: de zoektocht gaat een niveau per kaart diep en rekent aan de bladeren
        # double dummy op dezelfde thread; op de gewone stapel van Windows kan dat overlopen (de app sluit dan af)
        k = bigstack.call(self.L.te_search, self.h, _cid(card), M, seconds, name='rdd-engine')
        if k == -1:
            raise OutOfTime()
        if k == -2:
            raise progress.Cancelled('afgebroken')
        if k == -3:
            from .technisch import OutOfMemory
            raise OutOfMemory()
        out = []; buf = (ctypes.c_uint64 * self.words)()
        for j in range(k):
            self.L.te_front_bits(self.h, j, buf)
            out.append(int.from_bytes(bytes(buf), 'little'))
        return out

    def strategy(self, j, full=False):
        """Strategie van front-element j. Standaard lui: de motor houdt de boom vast en geeft knopen pas als ze gelezen
        worden (de hele boom kan miljoenen knopen hebben, de pagina leest er hoogstens een paar duizend).
        full=True: de hele boom als tuples (voor de tests)."""
        if full:
            n = self.L.te_front_json(self.h, j, None, 0); b = ctypes.create_string_buffer(n + 1)
            self.L.te_front_json(self.h, j, b, n + 1)
            return _conv(json.loads(b.raw[:n].decode()))
        return self.node(self.L.te_strat_root(self.h, j))

    def node(self, h):
        memo = self.__dict__.setdefault('_memo', {})
        if h in memo:
            return memo[h]
        b = ctypes.create_string_buffer(256)
        n = self.L.te_strat_node(self.h, h, b, 256)
        if n > 256:
            b = ctypes.create_string_buffer(n); self.L.te_strat_node(self.h, h, b, n)
        x = json.loads(b.raw[:n].decode())
        if x[0] == 'speel':
            o = _Speel(self, x[1], x[2], x[3])
        elif x[0] == 'verdediging':
            o = ('verdediging', _Verd(self, x[1]))
        else:
            o = (x[0],)
        memo[h] = o
        return o

    def stats(self):
        a = (ctypes.c_uint64 * 9)(); self.L.te_stats(self.h, a)
        return dict(zip(('nodes', 'leaves', 'dd_calls', 'tt_hits', 'skips', 'cuts', 'sd_swaps', 'mem_peak', 'mem_clears'), list(a)))
