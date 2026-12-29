"""Tables from a source to one CSV layout: one line per table, no player names. Used by the steps in this folder."""
import collections, functools, gzip, hashlib, json, os, re
SEATS, RANKS, STR = 'NESW', 'AKQJT98765432', 'CDHSN'
COLS = ['source', 'id', 'deal_id', 'event', 'year', 'level', 'scoring', 'dealer', 'vul', 'deal_pbn', 'auction', 'contract', 'declarer', 'tricks', 'lead', 'final_test', 'usable']
VUL = {'0': 'none', 'o': 'none', 'none': 'none', '-': 'none', 'n': 'NS', 'ns': 'NS', 'n-s': 'NS', 'e': 'EW', 'ew': 'EW', 'e-w': 'EW', 'b': 'both', 'both': 'both', 'all': 'both'}
CALL = {'D': 'X', 'DBL': 'X', 'R': 'XX', 'RDBL': 'XX', 'PASS': 'P', '-': 'P'}
VERSUS = re.compile(r'\b(vs?|versus|contre|tegen)\b\.?', re.I)

@functools.lru_cache(200000)
def deal(p):
    """N: and the four hands with sorted cards, '' unless it is exactly one pack."""
    p = p.strip().upper().replace('10', 'T')
    if len(p) < 60 or p[1] != ':' or p[0] not in SEATS: return ''
    h = p[2:].split()
    if len(h) != 4: return ''
    k = SEATS.index(p[0]); by = {}; seen = set()
    for i, x in enumerate(h):
        s = x.split('.')
        if len(s) != 4 or sum(map(len, s)) != 13: return ''
        for j, y in enumerate(s):
            for c in y:
                if c not in RANKS: return ''
                seen.add((j, c))
        by[SEATS[(k + i) % 4]] = '.'.join(''.join(sorted(y, key=RANKS.index)) for y in s)
    return 'N:' + ' '.join(by[s] for s in SEATS) if len(seen) == 52 else ''

@functools.lru_cache(400000)
def auction(a, dealer):
    """(text, contract, declarer) of a finished legal auction; last passes that are missing are added. None if not legal or not finished."""
    if dealer not in SEATS or not a or not dealer: return None
    out, last, dbl, ps, first = [], None, 0, 0, {}
    k = SEATS.index(dealer)
    for w in a.upper().replace('!', '').split():
        w = CALL.get(w, w); w = re.sub(r'^([1-7])NT$', r'\1N', w); s = (k + len(out)) % 4
        if ps >= 3 and (last or ps >= 4): return None
        if w == 'P': ps += 1
        elif w == 'X':
            if not last or dbl or (s - last[2]) % 2 == 0: return None
            dbl, ps = 1, 0
        elif w == 'XX':
            if dbl != 1 or (s - last[2]) % 2: return None
            dbl, ps = 2, 0
        elif re.fullmatch('[1-7][CDHSN]', w):
            v = int(w[0]) * 5 + STR.index(w[1])
            if last and v <= last[0]: return None
            last, dbl, ps = (v, w, s), 0, 0; first.setdefault((s % 2, w[1]), s)
        else: return None
        out.append(w)
    if not last: return (' '.join(out), 'P', '') if ps == 4 else None
    added = 3 - ps
    return ' '.join(out + ['P'] * added), last[1] + 'X' * dbl, SEATS[first[last[2] % 2, last[1][1]]], added

def final_deals(prive):
    return {deal(json.loads(l)['deal']) for n, l in enumerate(open(f'{prive}/spellen/vugraph/tafels.jsonl'), 1) if n >= 879}

def event(name):
    """Event name; a title with two teams against each other holds captains' names, so it becomes a number."""
    n = ' '.join(name.split()); return 'event-' + hashlib.md5(n.encode()).hexdigest()[:8] if VERSUS.search(n) else n

def year(*t):
    for x in t:
        m = re.search(r'(?<!\d)(19[5-9]\d|20[0-2]\d)(?!\d)', x or '')
        if m: return m[1]
    return ''

class Out:
    def __init__(s, source, final): s.source, s.final, s.n, s.rows, s.seen = source, final, collections.Counter(), [], set()
    def add(s, id, ev, yr, scoring, dealer, vul, pbn, auc, contract, declarer, tricks, lead, play='', level=''):
        n = s.n; n['read'] += 1; p = deal(pbn); dealer = dealer.upper()[:1]; vul = VUL.get(vul.lower(), '')
        if len(play) > 60 and p:                       # the same table stored twice
            h = hashlib.md5(f'{p}|{auc}|{declarer}|{play}'.encode()).digest()[:10]
            if h in s.seen: n['stored twice, left out'] += 1; return
            s.seen.add(h)
        r = auction(auc, dealer); n['auction in source'] += bool(auc.strip())
        if r and len(r) > 3 and r[3]: n['last passes added'] += 1
        if auc.strip() and not r: n['auction unfinished or not legal, left empty'] += 1
        ok = bool(r) and r[1] == contract and r[2] == declarer
        if r and not ok: n['auction and contract differ'] += 1
        tricks = str(tricks); tricks = tricks[:-2] if tricks.endswith('.0') else tricks
        if not re.fullmatch(r'\d|1[0-3]', tricks): tricks = ''
        if contract == 'P': tricks = ''
        res = contract == 'P' or bool(tricks); lead = lead.strip().upper().replace('10', 'T')
        if p and declarer and lead:
            h = p[2:].split()[(SEATS.index(declarer) + 1) % 4].split('.')
            if not (len(lead) == 2 and lead[0] in 'SHDC' and lead[1] in h['SHDC'.index(lead[0])]): lead = ''; n['lead not in the hand, left empty'] += 1
        elif len(lead) != 2: lead = ''
        u = bool(p and ok and res and vul); ft = int(p in s.final) if p else 0
        for k, v in dict(tables=1, **{'four hands': bool(p), 'full auction': bool(r), 'result': res, 'hands, auction and result': bool(p and r and res), 'usable': u, 'final_test': ft, 'lead': bool(lead), 'year': bool(yr), 'passed out': contract == 'P'}).items(): n[k] += int(v)
        s.rows.append((s.source, id, hashlib.md5(f'{p}|{dealer}|{vul}'.encode()).hexdigest()[:12] if p else '', event(ev), yr, level, scoring, dealer, vul, p, r[0] if r else '', contract, declarer, tricks, lead, ft, int(u)))
    def save(s, prive, full, part=550000):
        import csv
        d = f'{prive}/tafels'; os.makedirs(d, exist_ok=True); R = s.rows
        def w(f, rows):
            c = csv.writer(f, lineterminator='\n'); c.writerow(COLS); c.writerows(rows)
        with open(f'{d}/{s.source}-first-1000.csv', 'w', encoding='utf-8', newline='') as f: w(f, R[:1000])
        s.n['different deals'] = len({r[2] for r in R if r[2]}); s.n['events'] = len({r[3] for r in R})
        json.dump(dict(s.n), open(f'{d}/{s.source}-counts.json', 'w'), indent=1); print(json.dumps(dict(s.n), indent=1))
        if full:
            for i in range(0, len(R), part):
                with gzip.open(f'{d}/{s.source}-{i // part + 1}.csv.gz', 'wt', encoding='utf-8', newline='', compresslevel=9) as f: w(f, R[i:i + part])
