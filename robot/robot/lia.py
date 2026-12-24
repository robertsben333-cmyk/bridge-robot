"""Wanneer seint partner houding, aantal of kleurvoorkeur op een uitkomst van zijn partner? De voorwaarden van Lia, de robot van IntoBridge
(https://intobridge.com/blog/lias-carding-explained/), in onze eigen richting: laag moedigt aan, laag is even. Proef; onze afspraken staan elders.
  SA      houding alleen onder partners A, K of Q; anders aantal
  troef   kleurvoorkeur bij een singleton of renonce op tafel; houding bij precies drie kaarten op tafel, met uitzonderingen; anders aantal"""
def eerste(S, oud):
    def f(sit, led, lead, ag, use_holding=True, seen=frozenset()):
        r = S.rank_of(lead); tafel = {S.rank_of(c) for c in sit.dummy_original(led)}; n = len(tafel)
        if sit.is_trump(led): return oud(sit, led, lead, ag, use_holding, seen)
        if sit.strain == S.NOTRUMP: return oud(sit, led, lead, ag, use_holding, seen) if r <= 2 else 'count'
        if n <= 1: return 'suit_preference'
        if n == 3 and r <= 2: return 'attitude' if (r == 0 and 2 not in tafel) or (r == 1 and not tafel & {3, 4}) or (r == 2 and 0 in tafel and 1 not in tafel) else 'count'
        eerste_kleur = S.suit_of((sit.tricks[0] if sit.tricks else sit.current)[0][1])
        return 'attitude' if r == 0 and led != eerste_kleur else 'count'
    return f
def zet():
    from robotlab.carding import signals as S
    if not getattr(S, '_lia', 0): S._first_type = eerste(S, S._first_type); S._lia = 1
