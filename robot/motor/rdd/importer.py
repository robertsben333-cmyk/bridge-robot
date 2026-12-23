"""Deals in: BBO LIN (a handviewer link, a LIN string or a .lin file with many boards) and PBN files with many boards.
Deals out: saved spellen as one PBN file.

Every board comes back in the app's own terms:
  board     number or name ('3', 'Board 3')        dealer, vul ('none', 'NS', 'EW', 'both')
  hands     {seat: 'S.H.D.C'} for the hands given  auction  calls as the app writes them (1N, P, X, XX), or []
  contract  {'level', 'strain', 'dbl', 'decl'} or None (from the auction, else from the Contract tag)
  played    the cards in the order they were played  names  {seat: player} where the file has them
"""
import re
import urllib.parse

from . import deal as DL
from .play import trick_winner

SEATS, SUITS, RANKS = 'NESW', 'SHDC', 'AKQJT98765432'
LIN_DEALER = {'1': 'S', '2': 'W', '3': 'N', '4': 'E'}
LIN_VUL = {'o': 'none', '0': 'none', 'n': 'NS', 'e': 'EW', 'b': 'both'}
PBN_VUL = {'none': 'none', '-': 'none', 'love': 'none', 'ns': 'NS', 'ew': 'EW', 'all': 'both', 'both': 'both'}


class ImportError_(ValueError):
    pass


# ------------------------------------------------------------------ shared
def _call(c):
    c = c.replace('!', '').strip().upper().replace('NT', 'N').replace('SA', 'N')
    if c in ('P', 'PASS', 'AP'): return 'P'
    if c in ('D', 'X', 'DBL'): return 'X'
    if c in ('R', 'XX', 'RDBL'): return 'XX'
    return c if re.fullmatch(r'[1-7][SHDCN]', c) else None


def _card(c):
    c = c.strip().upper().replace('10', 'T')
    return c if re.fullmatch(r'[SHDC][AKQJT2-9]', c) else None


def _contract_of(calls, dealer):
    """Final contract and declarer of a finished auction, or None."""
    last = None; dbl = 0; first = {}
    for k, c in enumerate(calls):
        seat = SEATS[(SEATS.index(dealer) + k) % 4]
        if c[0] in '1234567':
            last = (int(c[0]), c[1], seat); dbl = 0
            first.setdefault(('NS' if seat in 'NS' else 'EW', c[1]), seat)
        elif c == 'X': dbl = 1
        elif c == 'XX': dbl = 2
    if last is None:
        return None
    return dict(level=last[0], strain=last[1], dbl=dbl, decl=first[('NS' if last[2] in 'NS' else 'EW', last[1])])


def _finish(b):
    """Contract from the auction when there is one; drop played cards that do not fit the deal."""
    if b.get('auction') and any(c[0] in '1234567' for c in b['auction']):
        a = b['auction']; tail = 0
        for c in reversed(a):
            if c != 'P': break
            tail += 1
        if tail < 3: a += ['P'] * (3 - tail)
        b['contract'] = _contract_of(a, b['dealer']) or b.get('contract')
    if b.get('played') and len(b.get('hands', {})) == 4 and b.get('contract'):
        try:
            from .play import replay
            replay(b['hands'], b['contract']['decl'], b['contract']['strain'], b['played'])
        except Exception:
            b['played'] = []
    return b


# ------------------------------------------------------------------ LIN
def _lin_hands(md):
    """md value ('3S...H...,S...,...,') -> dealer, {seat: 'S.H.D.C'}; a missing fourth hand is filled in."""
    dealer = LIN_DEALER.get(md[:1], 'N'); parts = md[1:].split(','); by = {}
    for seat, h in zip('SWNE', parts + [''] * 4):
        if not h.strip(): continue
        suits = {s: '' for s in SUITS}; cur = None
        for ch in h.upper().replace('10', 'T'):
            if ch in SUITS: cur = ch
            elif cur and ch in RANKS: suits[cur] += ch
        by[seat] = {s: ''.join(sorted(suits[s], key=RANKS.index)) for s in SUITS}
    if len(by) == 3:
        rest = {s: set(RANKS) for s in SUITS}
        for h in by.values():
            for s in SUITS: rest[s] -= set(h[s])
        miss = [x for x in 'SWNE' if x not in by][0]
        by[miss] = {s: ''.join(sorted(rest[s], key=RANKS.index)) for s in SUITS}
    return dealer, {s: '.'.join(h[x] for x in SUITS) for s, h in by.items() if sum(len(v) for v in h.values()) == 13}


def lin_text(text):
    """The LIN inside a BBO link (handviewer.html?lin=..., or any link with lin= in it), or the text itself."""
    t = text.strip()
    if re.match(r'^https?://', t, re.I) or 'lin=' in t[:300]:
        q = urllib.parse.urlparse(t).query or t.split('?', 1)[-1]
        lin = urllib.parse.parse_qs(q).get('lin')
        if not lin:
            raise ImportError_('in deze link staat geen spel (lin=...). Een korte link (bbo.to/...) eerst openen en '
                               'de lange link uit de adresbalk kopiëren, of in BBO "LIN kopiëren" gebruiken.')
        t = lin[0]
    return t.replace('\r', '').replace('\n', '')


def parse_lin(text):
    t = lin_text(text); tok = t.split('|'); boards, cur, names = [], None, {}
    def new(name=None):
        b = dict(board=name or str(len(boards) + 1), dealer='N', vul='none', hands={}, auction=[], played=[], names=dict(names))
        boards.append(b); return b
    for k in range(0, len(tok) - 1, 2):
        key, val = tok[k].strip().lower(), tok[k + 1]
        if key == 'pn':
            ps = val.split(','); names = {s: p for s, p in zip('SWNE', ps[:4]) if p}
            if cur is not None: cur['names'] = dict(names)
        elif key == 'qx':
            m = re.match(r'([oc]?)(\d+)', val.strip())
            cur = new((('open ' if m.group(1) == 'o' else 'gesloten ' if m.group(1) == 'c' else '') + m.group(2)) if m else val)
        elif key == 'md':
            if cur is None or cur['hands']: cur = new(cur['board'] if cur is not None and not cur['hands'] else None)
            cur['dealer'], cur['hands'] = _lin_hands(val)
        elif cur is None:
            continue
        elif key == 'ah': cur['board'] = val.strip() or cur['board']
        elif key == 'sv': cur['vul'] = LIN_VUL.get(val.strip().lower()[:1], 'none')
        elif key == 'mb':
            c = _call(val)
            if c: cur['auction'].append(c)
        elif key == 'pc':
            c = _card(val)
            if c and c not in cur['played']: cur['played'].append(c)
    boards = [_finish(b) for b in boards if b['hands']]
    if not boards:
        raise ImportError_('geen spel gevonden in deze LIN')
    return boards


# ------------------------------------------------------------------ PBN
_TAG = re.compile(r'^\[(\w+)\s+"([^"]*)"\]')


def parse_pbn(text):
    boards, cur, section = [], None, None
    def flush():
        if cur and cur.get('hands'):
            boards.append(_finish(cur))
    for raw in text.replace('\r', '').split('\n'):
        line = raw.strip()
        if not line or line.startswith('%') or line.startswith(';'):
            continue
        m = _TAG.match(line)
        if m:
            tag, val = m.group(1), m.group(2)
            if tag == 'Board' or (tag == 'Deal' and cur is not None and cur.get('hands')) or cur is None:
                if tag == 'Board' or cur is None or cur.get('hands'):
                    flush()
                    cur = dict(board=str(len(boards) + 1), dealer='N', vul='none', hands={}, auction=[], played=[], names={}, _cards=[])
            section = None
            if tag == 'Board': cur['board'] = val or cur['board']
            elif tag == 'Dealer' and val[:1].upper() in SEATS: cur['dealer'] = val[:1].upper()
            elif tag == 'Vulnerable': cur['vul'] = PBN_VUL.get(val.strip().lower(), 'none')
            elif tag == 'Deal':
                mm = re.match(r'^([NESW]):(.*)$', val.strip(), re.I)
                if mm:
                    first = SEATS.index(mm.group(1).upper())
                    for i, h in enumerate(mm.group(2).split()):
                        if h != '-' and h.count('.') == 3:
                            cur['hands'][SEATS[(first + i) % 4]] = h.upper().replace('10', 'T')
            elif tag in ('North', 'East', 'South', 'West') and val: cur['names'][tag[0]] = val
            elif tag == 'Contract':
                mm = re.match(r'^([1-7])(NT|[SHDCN])(XX|X)?$', val.strip().upper())
                if mm: cur['contract'] = dict(level=int(mm.group(1)), strain=mm.group(2)[0], dbl=len(mm.group(3) or ''), decl=cur.get('_decl', 'S'))
            elif tag == 'Declarer' and val[:1].upper() in SEATS:
                cur['_decl'] = val[:1].upper()
                if cur.get('contract'): cur['contract']['decl'] = cur['_decl']
            elif tag == 'Auction': section = 'auction'
            elif tag == 'Play' and val[:1].upper() in SEATS: section = 'play'; cur['_play_from'] = val[:1].upper()
            continue
        if cur is None or section is None:
            continue
        toks = re.sub(r'\{[^}]*\}|=\d+=|\$\d+', ' ', line).split()
        if section == 'auction':
            for t in toks:
                if t == '*': break
                c = _call(t)
                if c: cur['auction'].append(c)
        elif section == 'play':
            row = [t for t in toks if t != '*']
            if row: cur['_cards'].append(row)
    flush()
    for b in boards:                      # Play rows: one trick per row, the cards from the [Play] seat round
        rows = b.pop('_cards', []); start = b.pop('_play_from', None); b.pop('_decl', None)
        if not rows or not start or not b.get('contract'):
            continue
        strain = b['contract']['strain']; leader = start; out = []
        for row in rows:
            cards = {SEATS[(SEATS.index(start) + i) % 4]: _card(t) for i, t in enumerate(row[:4])}
            order = [SEATS[(SEATS.index(leader) + i) % 4] for i in range(4)]
            trick = [cards.get(s) for s in order]
            if any(c is None for c in trick):
                out += [c for c in trick[:next(i for i, c in enumerate(trick) if c is None)]]; break
            out += trick; leader = trick_winner(trick, leader, strain)
        b['played'] = out
        _finish(b)
    if not boards:
        raise ImportError_('geen spel gevonden in dit PBN-bestand')
    return boards


def parse_any(text):
    """A BBO link, a LIN string or file, or a PBN file."""
    t = text.lstrip('﻿').strip()
    if not t:
        raise ImportError_('niets geplakt')
    if '[Deal ' in t or '[Board ' in t:
        return parse_pbn(t)
    if 'lin=' in t or re.search(r'(^|\|)md\|', t):
        return parse_lin(t)
    if re.match(r'^[NESW]:\S', t, re.I):          # one PBN deal line
        return parse_pbn(f'[Deal "{t}"]')
    raise ImportError_('niet herkend: plak een BBO-link, LIN of PBN')


# ------------------------------------------------------------------ export
def _hands_of(owner):
    out = {}
    for s in SEATS:
        cards = [c for c, o in (owner or {}).items() if o == s]
        if len(cards) == 13:
            out[s] = '.'.join(''.join(r for r in RANKS if su + r in cards) for su in SUITS)
    return out


def to_pbn(saved):
    """Saved spellen -> one PBN text: per spel Event (the name), Board, Dealer, Vulnerable, Deal (unknown hands as -),
    Declarer, Contract and the Auction when the spel has one, and a note with the question and the summary."""
    vul = {'none': 'None', 'NS': 'NS', 'EW': 'EW', 'both': 'All'}
    out = []
    for i, x in enumerate(saved, 1):
        s = x.get('state') or {}; h = _hands_of(s.get('owner'))
        dealer = s.get('dealer') or 'N'
        out.append(f'[Event "{(x.get("name") or "").replace(chr(34), chr(39))}"]')
        out.append(f'[Date "{(x.get("saved") or "")[:10].replace("-", ".")}"]')
        out.append(f'[Board "{i}"]')
        out.append(f'[Dealer "{dealer}"]')
        out.append(f'[Vulnerable "{vul.get(s.get("vul"), "None")}"]')
        out.append(f'[Deal "N:{" ".join(h.get(seat, "-") for seat in SEATS)}"]')
        calls = s.get('calls') or []
        c = _contract_of(calls, dealer) if s.get('cmode') == 'auction' and calls else (
            dict(level=s.get('level'), strain=s.get('strain'), dbl=s.get('dbl') or 0, decl=s.get('decl')) if s.get('level') else None)
        if c:
            out.append(f'[Declarer "{c["decl"]}"]')
            out.append(f'[Contract "{c["level"]}{"NT" if c["strain"] == "N" else c["strain"]}{"X" * (c["dbl"] or 0)}"]')
        if s.get('cmode') == 'auction' and calls:
            out.append(f'[Auction "{dealer}"]')
            pb = ['Pass' if t == 'P' else t.replace('N', 'NT') for t in calls]
            for k in range(0, len(pb), 4): out.append(' '.join(pb[k:k + 4]))
        out.append(f'{{{x.get("mode", "")}: rdd Single Dummy Solver}}')
        out.append('')
    return '\n'.join(out)
