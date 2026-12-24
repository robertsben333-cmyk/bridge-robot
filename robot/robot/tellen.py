"""Tellen als leider: in SA de vaste slagen, in troef de verliezers. Zegt bij welke beslissingen het erom gaat.
Meting (bench.leiderverlies, 1.096 partijen): in SA verliest de robot alleen meer dan hij zelf verwacht als hij nog slagen tekortkomt;
in troef juist als het contract op schema ligt of een slag tekortkomt, dus daar wijst de telling een andere kant op."""
RK = 'AKQJT98765432'
def vast(x, y, weg):
    """vaste slagen in SA zonder een slag af te geven: per kleur de aaneengesloten hoogste kaarten, hoogstens de lengte van de langste hand"""
    n = 0
    for s in 'SHDC':
        k = [r for r in RK if s + r not in weg]; t = 0
        while t < len(k) and s + k[t] in x + y: t += 1
        n += min(t, max(sum(c[0] == s for c in x), sum(c[0] == s for c in y)))
    return n
def verliezers(x, y, weg, tr):
    """verliezers vanuit de hand met de langste troef: per kleur de eerste drie rondes min de hoogste drie die wij samen hebben"""
    h, o = (x, y) if sum(c[0] == tr for c in x) >= sum(c[0] == tr for c in y) else (y, x); n = 0
    for s in 'SHDC': l = min(3, sum(c[0] == s for c in h)); k = [r for r in RK if s + r not in weg][:l]; n += sum(s + r not in h + o for r in k)
    return n
def tekort(B, hands, played, won):
    """slagen die nog tekort zijn voor het contract, volgens de telling die bij de soort hoort"""
    weg = set(played); x, y = ([c for c in h if c not in weg] for h in hands.values())
    if B.strain == 'N': return B.need - won - vast(x, y, weg)
    return verliezers(x, y, weg, B.trump) - (13 - len(played) // 4 - (B.need - won))
def spannend(B, hands, played, won): t = tekort(B, hands, played, won); return t >= 1 if B.strain == 'N' else t <= 1
