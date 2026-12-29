"""Tables from a source to one CSV layout: one line per table, no player names. Used by the steps in this folder."""
import collections, csv, functools, gzip, hashlib, hmac, json, os, re, unicodedata
SEATS, RANKS, STR = 'NESW', 'AKQJT98765432', 'CDHSN'
COLS = ['source', 'id', 'deal_id', 'event', 'year', 'level', 'scoring', 'dealer', 'vul', 'deal_pbn', 'auction', 'contract', 'declarer', 'tricks', 'lead', 'final_test', 'usable', 'player_N', 'player_E', 'player_S', 'player_W', 'alerts']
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

KEY = None
@functools.lru_cache(None)
def person(name):
    """The same code for the same name in every source ('Ron Smith' = 'SMITH, Ron'); '' if there is no name."""
    t = unicodedata.normalize('NFKD', name).lower(); t = sorted(re.findall(r'[^\W_]+', ''.join(c for c in t if not unicodedata.combining(c))))
    if len(''.join(t)) < 2: return ''
    return hmac.new(KEY, ' '.join(t).encode(), hashlib.sha256).hexdigest()[:10]

def final_deals(prive):
    global KEY; KEY = open(f'{prive}/tafels/player-key.txt').read().strip().encode()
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
    """Writes SOURCE-1.csv.gz, -2 ... (under 90 MB each), SOURCE-first-1000.csv and SOURCE-counts.json."""
    def __init__(s, source, final, folder, names=frozenset()):
        s.source, s.final, s.n, s.seen, s.d, s.part, s.f, s.names = source, final, collections.Counter(), set(), folder, 0, None, names
        s.deals, s.events, s.evc, s.pairs = set(), set(), {}, collections.Counter(); os.makedirs(folder, exist_ok=True); s.next()
        s.small = open(f'{folder}/{source}-first-1000.csv', 'w', encoding='utf-8', newline=''); s.sw = csv.writer(s.small, lineterminator='\n'); s.sw.writerow(COLS)
    def next(s):
        if s.f: s.f.close()
        s.part += 1; s.p = f'{s.d}/{s.source}-{s.part}.csv.gz'; s.f = gzip.open(s.p, 'wt', encoding='utf-8', newline='', compresslevel=6); s.w = csv.writer(s.f, lineterminator='\n'); s.w.writerow(COLS)
    def event(s, ev):
        """Event name, but a number when it holds the full name of somebody who played, or two teams against each other."""
        if ev not in s.evc:
            e = event(ev)
            if s.names and not e.startswith('event-'):
                t = re.findall(r'\w+', e.lower())
                if any(' '.join(t[i:i + k]) in s.names for k in (2, 3, 4) for i in range(len(t) - k + 1)): e = 'event-' + hashlib.md5(e.encode()).hexdigest()[:8]
            s.evc[ev] = e; s.n['event titles with a name, made a number'] += e.startswith('event-')
        return s.evc[ev]
    def add(s, id, ev, yr, scoring, dealer, vul, pbn, auc, contract, declarer, tricks, lead, play='', level='', alerts='', who=('', '', '', '')):
        n = s.n; n['read'] += 1; p = deal(pbn); who = tuple(person(x or '') for x in who); dealer = dealer.upper()[:1]; vul = VUL.get(vul.lower(), '')
        if len(play) > 60 and p:                       # the same table stored twice
            h = hashlib.md5(f'{p}|{auc}|{declarer}|{play}'.encode()).digest()[:10]
            if h in s.seen: n['stored twice, left out'] += 1; return
            s.seen.add(h)
        r = auction(auc, dealer); has = bool(auc.strip()); n['auction in source'] += has
        if r and len(r) > 3 and r[3]: n['last passes added'] += 1
        if has and not r: n['auction unfinished or not legal, left empty'] += 1
        if contract == 'P': declarer = ''
        ok = bool(r) and r[1] == contract and r[2] == declarer
        if r and contract and not ok: n['auction and contract differ'] += 1
        tricks = str(tricks); tricks = tricks[:-2] if tricks.endswith('.0') else tricks
        if not re.fullmatch(r'\d|1[0-3]', tricks) or contract in ('', 'P'): tricks = ''
        res = contract == 'P' or bool(tricks); lead = lead.strip().upper().replace('10', 'T')
        if lead and contract and declarer and p:
            h = p[2:].split()[(SEATS.index(declarer) + 1) % 4].split('.')
            if not (len(lead) == 2 and lead[0] in 'SHDC' and lead[1] in h['SHDC'.index(lead[0])]): lead = ''; n['lead not in the hand, left empty'] += 1
        else: lead = ''
        u = bool(p and ok and res and vul); ft = int(p in s.final) if p else 0; ev = s.event(ev)
        for k, v in (('tables', 1), ('four hands', p), ('full auction', r), ('result', res), ('hands, auction and result', p and r and res), ('usable', u), ('final_test', ft), ('lead', lead), ('year', yr), ('level', level), ('alerts', alerts), ('four players known', all(who)), ('passed out', contract == 'P')): n[k] += bool(v)
        did = hashlib.md5(f'{p}|{dealer}|{vul}'.encode()).hexdigest()[:12] if p else ''
        if p: s.deals.add(int(did, 16))
        s.events.add(ev); row = (s.source, id, did, ev, yr, level, scoring, dealer, vul, p, r[0] if r else '', contract, declarer, tricks, lead, ft, int(u), *who, alerts)
        for q in ((who[0], who[2]), (who[1], who[3])):
            if all(q) and r: s.pairs[min(q), max(q)] += 1
        s.w.writerow(row)
        if n['tables'] <= 1000: s.sw.writerow(row)
        if n['tables'] % 5000 == 0 and os.path.getsize(s.p) > 88e6: s.next()
    def save(s):
        s.f.close(); s.small.close(); s.n['different deals'] = len(s.deals); s.n['events'] = len(s.events); s.n['files'] = s.part; s.n['pairs with an auction'] = len(s.pairs); s.n['pairs with 50 auctions or more'] = sum(v >= 50 for v in s.pairs.values())
        json.dump(dict(s.n), open(f'{s.d}/{s.source}-counts.json', 'w'), indent=1); print(s.source, json.dumps(dict(s.n)), flush=True)
