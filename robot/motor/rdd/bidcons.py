"""Constraints per hand from an auction, for the v10 model: what each call showed in vugraph, as the 5th to 95th
percentile of HCP and suit lengths over the hands that made that call after that auction (bidinfo.py, layer A: all
of vugraph, no system knowledge). The table (see TABLE) is fitted by bidinfo.Translator. Per hand the deepest of its
first three non-pass calls that the table knows (passes before them included) counts; with the old table the three
calls were counted per side."""
import json, os
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.environ.get('RDD_BIDINFO') or next((p for p in (os.path.join(HERE, 'data', 'bidinfo_A_hand.json'), os.path.join(HERE, 'data', 'bidinfo_A.json')) if os.path.exists(p)))
# bidinfo_A_hand.json (21 Dec 2026): fitted on all of vugraph (clean.pkl, 1.76 mln tables, 39.408 auction prefixes) with
# the first 3 non-pass calls per hand ('cap': 'hand'). bidinfo_A.json (old): vugraph_recent only, 3 calls per side, so
# after 1N-2C-2S responder's 3N was never read. Bench (vugraph_recent, 3.609 tables, row by row): v10.3 Brier before
# the lead 0.0860 -> 0.0857, after the lead 0.0770 -> 0.0769: the same within the margin; the fix is about correct
# constraints (what the leader knows), not about the make chance. A 4th call per hand changes 42 of 3.638 tables, no gain.
# A table with 12 fields per hand is read too.
SEATS = 'NESW'; SUITS = 'SHDC'
TOK = {'D': 'X', 'X': 'X', 'DBL': 'X', 'R': 'XX', 'XX': 'XX', 'RDBL': 'XX', 'PASS': 'P', 'PAS': 'P', 'P': 'P'}


@lru_cache(1)
def table():
    return json.load(open(TABLE, encoding='utf-8'))


def _calls(auction):
    out = []
    for t in str(auction).replace(',', ' ').replace('-', ' ').upper().split():
        t = t.replace('NT', 'N').replace('SA', 'N')
        out.append(TOK.get(t, t))
    return out


def _keys_per_hand(calls, dealer, maxn=3):
    """Per seat the keys for the first maxn non-pass calls of that seat (passes before them included). The old rule
    (bidinfo.auction_keys) counted 3 calls per side, so after 1N-2C-2S the 3N of responder was never read."""
    d = SEATS.index(dealer); nonpass = {s: 0 for s in SEATS}; keys = {s: [] for s in SEATS}; prefix = []
    for i, c in enumerate(calls):
        s = SEATS[(d + i) % 4]; prefix.append(c)
        if i >= 3 and i == len(calls) - 1 and calls[i - 2:i + 1] == ['P', 'P', 'P']:
            break
        if nonpass[s] >= maxn: continue
        if c != 'P': nonpass[s] += 1
        keys[s].append(' '.join(prefix))
    return keys


def from_auction(auction, dealer):
    """{seat: {'hcp': [lo, hi], 'len': {'S': [lo, hi], ...}, 'n': hands, 'key': auction prefix, 'exact': bool}} for
    every seat that made a call. exact False: the last call was not in the table, an earlier one of that hand was."""
    import sys
    vend = os.path.join(HERE, '_vendor')
    if vend not in sys.path: sys.path.insert(0, vend)
    import bidinfo
    dealer = str(dealer).upper()[:1]
    if dealer not in SEATS: raise ValueError('dealer needed: N, E, S or W')
    calls = _calls(auction)
    tab = table(); per_hand = tab.get('cap') == 'hand'
    keys = _keys_per_hand(calls, dealer, int(tab.get('maxn', 3))) if per_hand else bidinfo.auction_keys(' '.join(calls), dealer, 3)
    T = tab['keys']; out = {}
    for s in SEATS:
        ks = keys.get(s) or []
        for depth in range(len(ks) - 1, -1, -1):
            v = T.get(ks[depth])
            if v:
                lo, hi, n = v
                b = dict(hcp=[lo[0], hi[0]], len={su: [lo[i + 1], hi[i + 1]] for i, su in enumerate(SUITS)})
                if len(lo) >= 12:        # the 12-field box as the v10.3 translator gives it (consbox reads it as it stands)
                    b.update(suit_hcp={su: [lo[5 + i], hi[5 + i]] for i, su in enumerate(SUITS)}, controls=[lo[9], hi[9]],
                             longest=[lo[10], hi[10]], shortest=[lo[11], hi[11]])
                    b['label'] = f'{ks[depth]} (n={n}{"" if depth == len(ks) - 1 else ", eerder bod"})'
                else:
                    b.update(n=n, key=ks[depth], exact=depth == len(ks) - 1)
                from . import bidfreq as BF
                if BF.known(ks[depth]): b['freq'] = ks[depth]      # how often each hand type occurs (bidfreq.py)
                out[s] = b
                break
    return out
