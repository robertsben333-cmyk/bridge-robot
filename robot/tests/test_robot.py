"""python tests/test_robot.py: zonder Ben, ongeveer 2 minuten. Score, verdelingen, wat de speler mag zien en hele spellen."""
import contextlib, io, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot.player import *
torch.set_num_threads(1); P = Player(n=16); R = P.R


def spel(seed, auc, dealer, vul='none', scoring='IMPs'):
    r = random.Random(seed); c = CARDS[:]; r.shuffle(c); h = {s: c[i * 13:i * 13 + 13] for i, s in enumerate(SEATS)}; return h, Board(dealer, vul, auc, scoring)


def test_score():
    for a, x in [((4, 'S', 0, True, 10), 620), ((3, 'N', 1, False, 8), -100), ((3, 'N', 2, True, 6), -1600), ((2, 'H', 1, False, 9), 570), ((6, 'S', 0, False, 12), 980), ((1, 'C', 2, True, 8), 630), ((4, 'H', 1, True, 7), -800), ((7, 'N', 0, True, 13), 2220), ((2, 'S', 0, False, 8), 110)]: assert score(*a) == x, a
    assert Board('N', 'none', '1S P 2S X P 3H P P 3S P P P').dec == 'N' and Board('E', 'EW', '1H P 1S P 2S P P X P P XX P P P').dbl == 2


def test_verdelingen():
    """Eigen kaarten, dummy, gespeelde kaarten en renonces kloppen in elke verdeling."""
    for seed in range(6):
        h, B = spel(seed, '1N P 3N P P P', 'S'); hist = []; r = random.Random(seed)
        while len(hist) < 22:
            seats, _, mv = R.history_seats(hist, 'W', None); left = [c for c in h[mv] if c not in hist]
            if len(hist) % 4: left = [c for c in left if c[0] == hist[len(hist) // 4 * 4][0]] or left
            hist.append(r.choice(left))
        seats, _, _ = R.history_seats(hist, 'W', None)
        for v in 'WES':
            D, w, _ = P.deals(B, {v: h[v], 'N': h['N']}, hist, v); assert abs(w.sum() - 1) < 1e-9
            for d in D:
                assert sorted(d[v]) == sorted(h[v]) and sorted(d['N']) == sorted(h['N']) and sorted(sum(d.values(), [])) == sorted(CARDS) and all(len(x) == 13 for x in d.values())
                for q, (s, c) in enumerate(zip(seats, hist)):
                    assert c in d[s]; led = hist[q // 4 * 4][0]
                    if c[0] != led: assert not [x for x in d[s] if x[0] == led and x not in hist[:q]]


def test_zicht():
    """De handen die een speler niet ziet, veranderen niets aan zijn keuze: card en lead krijgen ze niet eens te lezen."""
    h, B = spel(3, '1S P 2S P 4S P P P', 'S'); hist = [h['W'][0]]
    class Hands(dict):
        def __getitem__(s, k): assert k in ('S', 'N'), f'gluurt bij {k}'; return dict.__getitem__(s, k)
    P.card(B, Hands(h), hist)


def test_spelen():
    for seed, auc, dl, vul, sc in [(1, '1N P 3N P P P', 'S', 'none', 'IMPs'), (2, '1S P 2S P 4S P P P', 'E', 'both', 'MP'), (3, 'P P P 1D X XX P P P', 'N', 'EW', 'IMPs')]:
        h, B = spel(seed, auc, dl, vul, sc); hist = []; du = R.PARTNER[B.dec]; t = time.time()
        while len(hist) < 52:
            mv = R.history_seats(hist, R.LHO[B.dec], B.trump)[2]; v = B.dec if mv == du else mv
            with contextlib.redirect_stdout(io.StringIO()): c, _ = P.lead(B, h[mv]) if not hist else P.card(B, {v: h[v], du: h[du]}, hist)
            left = [x for x in h[mv] if x not in hist]; assert c in left
            if len(hist) % 4 and c[0] != hist[len(hist) // 4 * 4][0]: assert not [x for x in left if x[0] == hist[len(hist) // 4 * 4][0]], 'verzaakt'
            hist.append(c)
        print(f'  {B.level}{B.strain} {B.dec}: {sum(w in (B.dec, du) for w in R.history_seats(hist, R.LHO[B.dec], B.trump)[1])} slagen, {time.time() - t:.0f} s')


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok  ', n)
    print('ROBOT OK')
