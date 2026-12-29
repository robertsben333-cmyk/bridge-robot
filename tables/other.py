"""python other.py SOURCE FILE OUT_DIR PRIVATE_REPO : one source from its own table file to the shared layout."""
import csv, glob, gzip, json, os, re, sys
import conv
src, path, out, prive = sys.argv[1:5]; csv.field_size_limit(10**8); final = conv.final_deals(prive)
SC = lambda x: 'IMPs' if x.upper().startswith('IMP') else 'BAM' if x.upper().startswith('BAM') else 'MP' if x.upper().startswith('M') else ''
rows = lambda: csv.DictReader(gzip.open(path, 'rt', encoding='utf-8', newline=''))
def contract(c, raw=''):
    c = c.upper().replace(' ', '').replace('NT', 'N')
    if re.fullmatch('[1-7][CDHSN]X{0,2}', c): return c
    return 'P' if c in ('P', 'PASS', 'PASSED', 'PASSEDOUT') or raw.upper().replace(' ', '') in ('P', 'PASS', 'PASSEDOUT') else ''
def names():
    N = set(); cols = None
    for r in rows():
        if cols is None: cols = [c for c in r if re.fullmatch('player_[NESW]|[NESW]_name', c)]
        if not cols: break
        for c in cols: N.add(r[c])
    N = {' '.join(re.findall(r'\w+', x.lower())) for x in N}; return frozenset(x for x in N if ' ' in x and len(x) > 6)
if src == 'lovebridge':
    SEAT = {'NORTH': 'N', 'EAST': 'E', 'SOUTH': 'S', 'WEST': 'W'}; VUL = {'NONE': 'none', 'NS': 'NS', 'EW': 'EW', 'NORTH_SOUTH': 'NS', 'EAST_WEST': 'EW', 'BOTH': 'both', 'ALL': 'both'}; RK = {'11': 'J', '12': 'Q', '13': 'K', '14': 'A', '10': 'T'}
    call = lambda b: {'P': 'P', 'D': 'X', 'R': 'XX'}.get(b) or (b if b in ('X', 'XX') else b[1:] + b[0])
    def load(f):
        try: return json.load(gzip.open(f))
        except Exception: return None
    F = sorted(glob.glob(path + '/*.json.gz')); N = set(); bad = 0
    for f in F:
        for t in (load(f) or {}).get('tables', []):
            for e in t.get('events', []):
                if e.get('tt') == 'FULL': N |= {' '.join(re.findall(r'\w+', ((v or {}).get('name') or '').lower())) for v in ((e.get('payload') or {}).get('ps') or {}).values()}
    o = conv.Out(src, final, out, frozenset(x for x in N if ' ' in x and len(x) > 6)); i = 0
    for f in F:
        d = load(f)
        if d is None: bad += 1; continue
        m = d.get('meta', {}); B = {str(b['boardNumber']): b for b in d.get('boards', [])}; rec = {}
        for t in d.get('tables', []):
            full = res = lead = None
            for e in t.get('events', []):
                tt, pl = e.get('tt'), e.get('payload') or {}
                if tt == 'FULL' and full is None: full = pl
                elif tt == 'END_GAME': res = pl
                elif tt == 'PLAY_CARD' and lead is None: lead = pl.get('c')
            if full is None: continue
            bg = full.get('bg') or []; tr = full.get('tr') or []; lead = lead or ((tr[0].split(',') + ['', ''])[1] if tr else '')
            ps = full.get('ps') or {}; rec[str(t.get('board')), t.get('ns')] = (' '.join(call(x['bv']) for x in bg), '; '.join(f"{k}={' '.join(str(x['expl']).split())}" for k, x in enumerate(bg) if x.get('expl')), res or full.get('orRes') or {}, lead or '', tuple((ps.get(x) or {}).get('name') or '' for x in 'NESW'))
        name = ' / '.join(x for x in (m.get('tournamentName'), m.get('eventName'), m.get('namePlus')) if x); yr = (m.get('startDateTime') or '')[:4]; sc = SC(m.get('calcType') or ''); seen = set(); Q = d.get('freq') or {}
        def put(bno, k, c, dec, tricks, lead):
            global i
            b = B.get(bno)
            if not b or not b.get('hands'): return
            a = rec.get(k, ('', '', {}, '', ('',) * 4)); i += 1
            o.add(i, name, yr, sc, SEAT.get(b.get('dealer'), ''), VUL.get(b.get('vulnerability'), ''), 'N:' + ' '.join('.'.join(b['hands'][s]) for s in SEAT), a[0], c, dec, tricks, lead, alerts=a[1], who=a[4])
        for bno, L in (Q.items() if isinstance(Q, dict) else []):
            for r in L:
                c = contract((r.get('contract') or '')); dec = r.get('declarer') or ''; k = (str(bno), (r.get('registrations') or {}).get('N-S'))
                if r.get('jury') or not c or c != 'P' and (r.get('result') is None or dec not in list('NESW')): continue
                seen.add(k); put(str(bno), k, c, dec, '' if c == 'P' else int(c[0]) + 6 + int(r['result']), r.get('lead') or '')
        for k, (a, al, res, lead, _) in rec.items():
            cd = res.get('cdto') or {}
            if k in seen: continue
            if cd.get('pass') == 't': put(k[0], k, 'P', '', '', ''); continue
            c = contract(f"{cd.get('level')}{cd.get('suit')}{ {'D': 'X', 'R': 'XX'}.get(cd.get('mod') or '', '')}")
            if c and cd.get('dec') in list('NESW') and res.get('trick') is not None: put(k[0], k, c, cd['dec'], int(res['trick']), lead[1:2] + RK.get(lead[2:], lead[2:]) if isinstance(lead, str) else '')
    o.n['files not readable'] = bad; o.save(); sys.exit()
o = conv.Out(src, final, out, names()); n = 0
G = lambda r, k: r.get(k) or ''
def WHO(r):
    if 'player_N' in r: return [r['player_' + s] or '' for s in 'NESW']
    if 'N_name' in r and r['N_name']: return [r[s + '_name'] or '' for s in 'NESW']
    if src in ('wbf', 'pzbs_mp', 'pzbs_kongres', 'pzbs_eks', 'pzbs_1l'):         # 'A - B' in one field: the order in the pair is not known
        a, b = (re.split(r'\s+[-–&/]\s+', G(r, k).strip()) for k in (('ns_pair', 'ew_pair') if src == 'wbf' else ('pair_ns', 'pair_ew')))
        if len(a) == len(b) == 2 and all(' ' in x for x in a + b): return [a[0], b[0], a[1], b[1]]
    return [''] * 4
for r in rows():
    n += 1; id = n; play = G(r, 'play'); level = ''; ev = G(r, 'event')
    if src == 'vugraph-recent':
        if int(r['seg']) < 87956: continue
        id = f'R{n}'
    if src == 'acbl': ev = f"{G(r, 'rating')} | {ev} | {G(r, 'mp_limit')} | {G(r, 'tournid')}"; level = G(r, 'str_table')
    elif src == 'wbf':
        ev = ' | '.join(x for x in (G(r, 'site'), G(r, 'category'), ev, G(r, 'stage')) if x)
    elif src.startswith('pzbs') or src in ('nbf', 'nbb', 'dbf', 'dbf_par', 'ebu', 'figb', 'bwebs'):
        dv = G(r, 'division'); ev = ev if dv in ev else f'{ev} | {dv}'
    yr = conv.year(G(r, 'date'), G(r, 'season'), '20' + r['site'][-2:] if src == 'wbf' and re.search(r'\.\d\d$', r['site']) else '', ev)
    if src == 'acbl' and G(r, 'adjusted') == '1': continue
    if G(r, 'adjusted') not in ('', '0'): o.n['adjusted score, left out'] += 1; continue
    c = contract(G(r, 'contract'), G(r, 'contract_raw'))
    if not c: o.n['no contract (not played or director), left out'] += 1; continue
    lead = '' if G(r, 'lead_ok') in ('suit', '0') else G(r, 'lead')
    o.add(id, ev, yr, SC(G(r, 'scoring')), G(r, 'dealer'), G(r, 'vul'), G(r, 'deal_pbn'), G(r, 'auction'), c, G(r, 'declarer') if G(r, 'declarer') in list('NESW') else '', G(r, 'tricks'), lead, play, level, ' '.join(G(r, 'alerts').split()), WHO(r))
o.save()
