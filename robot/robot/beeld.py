"""Het beeld dat een speler tijdens het spelen in zijn hoofd heeft, leesbaar en als dict: de vier handen, wat de anderen van mijn hand weten, en
het plan. Zelfde vorm als het beeld bij het bieden: players, sure, cards, shown, news, play {need, have, sources, danger, hide, line}.

  nieuw = beeld(B, hands, played, viewer, lay, w, vorig, bied)     lay, w: de gewogen verdelingen van Player.deals; vorig: het beeld van de vorige beurt
  tekst(nieuw)                                                      in zinnen
De verdelingen blijven de rekenkant; hier staat alleen wat ze samen zeggen. Zetels in de lijsten tellen vanaf de speler die de bieding opende."""
import numpy as np
SU = 'SHDC'; RK = 'AKQJT98765432'; SEATS = 'NESW'; NAAM = dict(S='spades', H='hearts', D='diamonds', C='clubs'); WIE = dict(N='North', E='East', S='South', W='West'); HP = dict(A=4, K=3, Q=2, J=1)
def grens(x, w, a, b): o = np.argsort(x, kind='stable'); k = np.cumsum(w[o]); return [int(x[o][min(len(o) - 1, np.searchsorted(k, a))]), int(x[o][min(len(o) - 1, np.searchsorted(k, b))])]
def punten(h): return sum(HP.get(c[1], 0) for c in h)
def lengte(h, s): return sum(c[0] == s for c in h)
def zetels(B): f = next((i for i, c in enumerate(B.calls) if c != 'P'), 0); i = SEATS.index(B.dealer) + f; return [SEATS[(i + k) % 4] for k in range(4)]
def gespeeld(B, played):
    """(zetel, kaart, kleur van de slag) per kaart, en de winnaars van de volle slagen"""
    v = (SEATS.index(B.dec) + 1) % 4; uit, win = [], []
    for t in range(0, len(played), 4):
        tr = played[t:t + 4]; uit += [(SEATS[(v + i) % 4], c, tr[0][0]) for i, c in enumerate(tr)]
        if len(tr) == 4: v = (v + max(range(4), key=lambda i: (tr[i][0] == B.trump, tr[i][0] == tr[0][0], -RK.index(tr[i][1])))) % 4; win.append(SEATS[v])
    return uit, win
def zeker(B, hands, played, viewer):
    """alleen feiten: per zetel laagste en hoogste punten en lengtes; dit wordt alleen smaller"""
    G, _ = gespeeld(B, played); open_ = {c for h in hands.values() for c in h}; uit = {}
    for z in SEATS:
        if z in hands: uit[z] = dict(p=[punten(hands[z])] * 2, **{s.lower(): [lengte(hands[z], s)] * 2 for s in SU}); continue
        eigen = [c for y, c, _ in G if y == z]; weg = {k for y, c, k in G if y == z and c[0] != k}; vrij = [s + r for s in SU for r in RK if s + r not in open_ and s + r not in played]; r = {}
        for s in SU: n = lengte(eigen, s); r[s.lower()] = [n, n if s in weg else min(13, n + min(lengte(vrij, s), 13 - len(eigen)))]
        for s in SU: y = s.lower(); r[y][0] = max(r[y][0], 13 - sum(r[t.lower()][1] for t in SU if t != s)); r[y][1] = min(r[y][1], 13 - sum(r[t.lower()][0] for t in SU if t != s))
        uit[z] = dict(p=[punten(eigen), punten(eigen) + sum(sorted((HP.get(c[1], 0) for c in vrij if c[0] not in weg), reverse=True)[:13 - len(eigen)])], **r)
    return uit
def getoond(B, hands, played, viewer, bied):
    """wat iedereen van mijn hand kan weten: de bieding, plus mijn gespeelde kaarten"""
    f = zeker(B, {z: h for z, h in hands.items() if z == [SEATS[(SEATS.index(B.dec) + 2) % 4]][0] and z != viewer}, played, viewer)[viewer]; b = (bied or {}).get(viewer) or {}; uit = {}
    for k, (lo, hi) in f.items(): x, y = b.get(k, (lo, hi)); uit[k] = [max(lo, x), min(hi, y)] if max(lo, x) <= min(hi, y) else [lo, hi]      # past de bieding niet meer bij de kaarten, dan gelden de kaarten
    return uit
def beeld(B, hands, played, viewer, lay, w, vorig=None, bied=None):
    """hands: {zetel: 13 kaarten} van de speler en de dummy; bied: {zetel: {p, s, h, d, c}} zoals de bieding ze toonde"""
    w = np.asarray(w, float); w = w / w.sum(); du = SEATS[(SEATS.index(B.dec) + 2) % 4]; Z = zetels(B); G, win = gespeeld(B, played); weg = set(played); side = {B.dec, du}; kans = {}; spelers = {}; kaarten = {}
    for z in SEATS:
        H = [d[z] for d in lay]; spelers[z] = dict(p=grens(np.array([punten(h) for h in H]), w, .05, .95), **{s.lower(): grens(np.array([lengte(h, s) for h in H]), w, .05, .95) for s in SU})
        if z not in hands: kans[z] = {s + r: float(w @ np.array([s + r in h for h in H], float)) for s in SU for r in 'AKQJ' if s + r not in weg and not any(s + r in h for h in hands.values())}
        kaarten[z] = dict(has=[c for c, p in kans.get(z, {}).items() if p >= .95], hasnt=[c for c, p in kans.get(z, {}).items() if p <= .05])
    nieuws = []
    for z in kans:
        for s in SU:
            if any(y == z and c[0] != s and k == s for y, c, k in G) and (not vorig or s not in vorig['_ren'][z]): nieuws.append(f'{WIE[z]} has no {NAAM[s]} left.')
        for c, p in kans[z].items():
            q = vorig['_kans'][z].get(c) if vorig else None
            if q is not None and abs(p - q) >= .3: nieuws.append(f'{WIE[z]} is now {"likely" if p >= .5 else "unlikely"} to have the {c[1]} of {NAAM[c[0]]} ({q:.0%} before, {p:.0%} now).')
        if vorig:
            for s in SU:
                (a, b), (x, y) = spelers[z][s.lower()], vorig['_spelers'][z][s.lower()]
                if a > y or b < x: nieuws.append(f'Surprise: {WIE[z]} seems to have {a} to {b} {NAAM[s]}, not {x} to {y}.')
    shown = getoond(B, hands, played, viewer, bied); d = dict(seat=Z.index(viewer), players=[spelers[z] for z in Z], sure=[zeker(B, hands, played, viewer)[z] for z in Z], cards=[kaarten[z] for z in Z], shown=shown, news=nieuws)
    d['play'] = plan(B, hands, played, viewer, lay, w, side, win, kans, vorig); d.update(_kans=kans, _spelers=spelers, _ren={z: {k for y, c, k in G if y == z and c[0] != k} for z in SEATS}, _z=Z); return d
def plan(B, hands, played, viewer, lay, w, side, win, kans, vorig):
    """slagen nodig, waar ze vandaan komen, wat gevaarlijk is, wat verborgen moet blijven en de lijn die blijft staan"""
    weg = set(played); leider = viewer in side; nodig = B.need if leider else 14 - B.need; gewonnen = sum((z in side) == leider for z in win); bron = []; vast = 0; mijn = {z: [c for c in h if c not in weg] for z, h in hands.items()}; gevaar = []
    if not leider: mijn = {viewer: mijn[viewer]}
    for s in SU:
        L = [lengte(h, s) for h in mijn.values()]; ons = {c for h in mijn.values() for c in h}; rest = [r for r in RK if s + r not in weg]; t = 0
        while t < len(rest) and s + rest[t] in ons: t += 1
        t = min(t, max(L)); vast += t
        if not leider: bron += [dict(suit=s.lower(), tricks=t, chance=1., how='top cards')] if t else []; continue
        tegen = np.array([max(sum(c[0] == s and c not in weg for c in d[z]) for z in SEATS if z not in mijn) for d in lay]); extra = np.maximum(0, max(L) - np.maximum(tegen, t)); p = float(w @ (extra > 0))
        if t: bron.append(dict(suit=s.lower(), tricks=t, chance=1., how='top cards'))
        if p >= .1 and max(L) >= 3: bron.append(dict(suit=s.lower(), tricks=int(round(float(w @ extra) / p)), chance=round(p, 2), how='long cards, once their high cards are gone'))
        if t < len(rest) and max(L) >= 2 and any(s + r in ons for r in rest[t + 1:t + 2]) and s + rest[t] in next(iter(kans.values()), {}):
            z = max(kans, key=lambda z: kans[z].get(s + rest[t], 0)); bron.append(dict(suit=s.lower(), tricks=1, chance=round(kans[z][s + rest[t]], 2), how=f'if {WIE[z]} has the {rest[t]}'))
        if B.strain == 'N' and t == 0 and rest and tegen.size and max(L) <= 1:
            n = float(w @ tegen)
            if n >= 2: gevaar.append(f'if they get in, they can take about {n:.0f} {NAAM[s]}')
    hon = [c for c in hands[viewer] if c[1] in 'AKQJ' and c not in weg]; lijn = (vorig or {}).get('play', {}).get('line'); tekort = nodig - gewonnen - vast; kies = [b for b in bron if b['chance'] < 1 or tekort <= 0]
    oud = next((b for b in kies if lijn and b['suit'] == lijn['suit']), None); beste = max(kies, key=lambda b: b['chance'] * min(b['tricks'], max(1, tekort)), default=None); m = oud if oud and oud['chance'] >= beste['chance'] - .15 else beste
    if lijn and m and m['suit'] != lijn['suit']: m = dict(m, changed=f'{NAAM[lijn["suit"].upper()]} no longer looks best')
    return dict(need=nodig, have=gewonnen, top=vast, sources=bron, danger=gevaar, hide=hon if len(weg) else [], line=m)
def rij(t): return f'{t["p"][0]}–{t["p"][1]} points, ' + ', '.join(f'{a}–{b} {NAAM[s]}' if a != b else f'{a} {NAAM[s]}' for s in SU for a, b in [t[s.lower()]])
def openbaar(d): return {k: v for k, v in d.items() if k[0] != '_'}
def tekst(d):
    Z = d['_z']; p = d['play']; o = list(d['news'])
    o += [f'{WIE[z]}: {rij(d["_spelers"][z])}' + (f'; has {", ".join(h["has"])}' if h['has'] else '') + '.' for z, h in zip(Z, d['cards']) if z in d['_kans']]
    o.append(f'They can know about my hand: {rij(d["shown"])}.')
    if p['hide']: o.append(f'They have not seen my {", ".join(p["hide"])}.')
    t = p['need'] - p['have'] - p['top']; o.append(f'I need {p["need"]} tricks, have won {p["have"]} and have {p["top"]} on top' + (f': {t} short.' if t > 0 else ': enough.'))
    m = p['line']
    if m and t > 0: o.append((f'Change of plan, {m["changed"]}: ' if 'changed' in m else 'Plan: ') + f'{m["tricks"]} more in {NAAM[m["suit"].upper()]} ({m["how"]}, {m["chance"]:.0%}).')
    return o + [x[0].upper() + x[1:] + '.' for x in p['danger']]
