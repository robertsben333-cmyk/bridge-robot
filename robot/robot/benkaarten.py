"""Hoe waarschijnlijk is een gespeelde kaart bij een hand? De speel- en uitkomstnetten van Ben, in torch en zonder TensorFlow.

Gewichten in kaartnet_ben.npz (bench/uit/kaart/export.py). De netten kijken alleen naar: eigen hand, de zichtbare hand (dummy; voor de
dummy zelf: de leider), de laatste slag, de slag tot nu toe, leider van de vorige slag, niveau en kleur. Er zit GEEN schatting van
verborgen handen of sampling in de invoer, dus voor een denkbeeldige hand is de invoer exact te maken. De uitkomst-invoer bevat wel
de uitvoer van Bens infonet (verwachte punten/verdeling van de anderen uit bieding + eigen hand), ook dat is een functie van hand en bieding.
Kaarten zijn 32-klassen: A K Q J T 9 8 en 'x' (7 en lager delen een plaats); een kans is dus de kans op de klasse.

Gebruik:  K = Kaartnet();  lp = K.logp(rel, own, played, level, strain, pub, lead=None)
  rel     0 leider, 1 uitkomer(links), 2 dummy, 3 rechts (zoals Board.rel); own (n,13) kaart-id's (suit*13+rank, SHDC, AKQJT98765432) van
          de ORIGINELE hand van die stoel, of (13,); pub: voor rel != 2 de dummy (13,), voor rel == 2 de hand van de leider (n,13) of (13,)
  played  alle kaarten tot nu toe in speelvolgorde, beginnend met de uitkomst; level 1..7; strain 'N','S','H','D','C'
  lead    (calls, dealer 0..3, vul 'none'/'NS'/'EW'/'both'): voegt voor rel == 1 de uitkomst toe als eerste kolom
  geeft (n, k) logkansen (k = kaarten van die stoel behalve de uitkomst, plus de uitkomst als lead gegeven) en de posities in played
          (K.pos). Een kaart die niet kan (niet in de hand, of niet bekend gekleurd) krijgt log(vloer)."""
import os
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
ST = 'NSHDC'; PI = {0: 3, 1: 0, 2: 1, 3: 2}                      # rel -> Bens spelersnummer (0 links, 1 dummy, 2 rechts, 3 leider)
def c32(c): return c // 13 * 8 + np.minimum(c % 13, 7)
def hand32(h):
    h = np.atleast_2d(np.asarray(h)); n = len(h); x = np.zeros((n, 32), np.float32); np.add.at(x, (np.repeat(np.arange(n), h.shape[1]), c32(h).ravel()), 1); return x
def hand24(h):
    h = np.atleast_2d(np.asarray(h)); n = len(h); x = np.zeros((n, 24), np.float32); np.add.at(x, (np.repeat(np.arange(n), h.shape[1]), (h // 13 * 6 + np.minimum(h % 13, 5)).ravel()), 1); return x
def calls_of(a):
    m = {'PASS': 'P', 'D': 'X', 'DBL': 'X', 'R': 'XX', 'RDBL': 'XX'}; return [m.get(c.upper(), c.upper().replace('NT', 'N')) for c in (a.split() if isinstance(a, str) else a)]
def bid_id(c): return 2 if c == 'P' else 3 if c == 'X' else 4 if c == 'XX' else 5 + (int(c[0]) - 1) * 5 + 'CDHSN'.index(c[1])
def contract(calls, dealer):
    """(niveau, kleur, dubbel 0/1/2, leider 0..3 absoluut N E S W)"""
    last = None; dbl = 0; first = {}
    for i, c in enumerate(calls):
        w = (dealer + i) % 4
        if c == 'X': dbl = 1
        elif c == 'XX': dbl = 2
        elif c != 'P': last = (int(c[0]), c[1], w); dbl = 0; first.setdefault((w % 2, c[1]), w)
    return last[0], last[1], dbl, first[last[2] % 2, last[1]]
def winner(cs, trump):
    """index (0..3) van de winnaar van vier kaarten"""
    l = cs[0] // 13; return max(range(4), key=lambda j: (cs[j] // 13 == trump) * 200 + (cs[j] // 13 == l) * 100 - cs[j] % 13)
class Kaartnet:
    def __init__(s, path=os.path.join(HERE, 'kaartnet_ben.npz'), bf16=None):
        z = np.load(path); s.W = {}
        for k in z.files:
            n, r = k.split('/')
            if r[0].isdigit() and r.count('_') == 2: i, t, j = r.split('_'); s.W.setdefault(n, {}).setdefault((int(i), t), {})[int(j)] = torch.from_numpy(z[k].astype(np.float32))
        s.eps = float(z['info/2_eps'] if 'info/2_eps' in z.files else 1e-3)
        s.M = {n: [(t, w) for (i, t), w in sorted(L.items())] for n, L in s.W.items()}
        s.dt = torch.bfloat16 if (bf16 if bf16 is not None else False) else torch.float32; s.pos = []
    # ---- netten
    @staticmethod
    def lstm(x, W, U, b):
        B, T = x.shape[:2]; xw = (x.reshape(B * T, -1) @ W).view(B, T, -1) + b; h = c = torch.zeros(B, U.shape[0]); out = []
        for t in range(T): i, f, g, o = (xw[:, t] + h @ U).chunk(4, 1); c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g); h = torch.sigmoid(o) * torch.tanh(c); out.append(h)
        return torch.stack(out, 1)
    @torch.inference_mode()
    def speel(s, naam, x, hv=None):
        """x (n,T,298) -> (n,T,32) kansen. Of hv (n,T,64) = de kandidaat-afhankelijke kolommen 0:64 en x (T,298) gedeeld."""
        L = s.M[naam]
        if hv is not None:
            W, b = L[0][1][0], L[0][1][1]; h = torch.relu((hv.reshape(-1, 64) @ W[:64]).view(hv.shape[0], hv.shape[1], -1) + (x[:, 64:] @ W[64:] + b))
        else: h = torch.relu(x @ L[0][1][0] + L[0][1][1])
        h = torch.relu(h @ L[1][1][0] + L[1][1][1]); h = s.lstm(h, *(L[2][1][j] for j in (0, 1, 2))); h = s.lstm(h, *(L[3][1][j] for j in (0, 1, 2)))
        return torch.softmax(h @ L[4][1][0] + L[4][1][1], -1)
    @torch.inference_mode()
    def uitkomst(s, naam, x, b):
        L = s.M[naam]; h = torch.cat([x, b], 1)
        for t in range(4): W, bb = L[t][1][0], L[t][1][1]; h = h @ W + bb; h = torch.relu(h) if t < 3 else torch.softmax(h, -1)
        return h
    @torch.inference_mode()
    def info(s, X):
        """X (n,T,193) -> hcp (n,T,3), vorm (n,T,12)"""
        L = s.M['info']; x = torch.from_numpy(X)
        x = s.lstm(x, *(L[0][1][j] for j in (0, 1, 2))); x = s.bn(x, 1)
        x = s.lstm(x, *(L[2][1][j] for j in (0, 1, 2))); x = s.bn(x, 3)
        x = s.lstm(x, *(L[4][1][j] for j in (0, 1, 2))); x = s.bn(x, 5)
        return x @ L[6][1][0] + L[6][1][1], x @ L[7][1][0] + L[7][1][1]
    def bn(s, x, k):
        w = s.M['info'][k][1]; g = w[0] / torch.sqrt(w[3] + s.eps); return x * g + (w[1] - w[2] * g)
    # ---- invoer
    def bidinfo(s, own, calls, dealer, vul, seat):
        """(n,15): hcp- en vormschatting van Bens infonet voor de stoel (absoluut 0..3) die uitkomt"""
        own = np.atleast_2d(np.asarray(own)); a = [0] * dealer + [bid_id(c) for c in calls]; n = len(own); nst = 1 + len(calls) // 4; i0 = seat
        while i0 < len(a) and a[i0] == 0: i0 += 4
        T = [i0 + 4 * k for k in range(nst)]; g = lambda i: 0 if i < 0 else (a[i] if i < len(a) else 1)
        v = [vul in ('NS', 'both'), vul in ('EW', 'both')]; X = np.zeros((n, nst, 193), np.float32); X[:, :, :2] = 1; X[:, :, 2] = v[seat % 2]; X[:, :, 3] = v[(seat + 1) % 2]
        h = hand24(own); sh = h.reshape(n, 4, 6).sum(2); hcp = (h.reshape(n, 4, 6)[:, :, :4] @ np.array([4, 3, 2, 1], np.float32)).sum(1)
        X[:, :, 4] = ((hcp - 10) / 4)[:, None]; X[:, :, 5:9] = ((sh - 3.25) / 1.75)[:, None]; X[:, :, 9:33] = h[:, None]
        for t, i in enumerate(T):
            for j, q in enumerate((4, 3, 2, 1)): X[:, t, 33 + 40 * j + g(i - q)] = 1
        p, q = s.info(X); return torch.cat([p[:, -1], q[:, -1]], 1)
    def lead_probs(s, own, calls, dealer, vul):
        """(n,32) kans per klasse voor de uitkomst, en (n,32) hand; own (n,13) of (13,)"""
        own = np.atleast_2d(np.asarray(own)); calls = calls_of(calls); lv, st, dbl, di = contract(calls, dealer); li = (di + 1) % 4; n = len(own)
        v = [vul in ('NS', 'both'), vul in ('EW', 'both')]; x = np.zeros((n, 42), np.float32); x[:, 0] = lv; x[:, 1 + ST.index(st)] = 1; x[:, 6] = dbl > 0; x[:, 7] = dbl > 1; x[:, 8] = v[li % 2]; x[:, 9] = v[di % 2]; hh = hand32(own); x[:, 10:] = hh
        p = s.uitkomst('lead_nt' if st == 'N' else 'lead_suit', torch.from_numpy(x), s.bidinfo(own, calls, dealer, vul, li)).numpy() * (hh > 0)
        return p / np.maximum(p.sum(1, keepdims=True), 1e-9), hh
    def rows(s, rel, played, level, strain, pub_holder_cards=None):
        """gedeelde rijen (T,298) zonder hand-kolommen, welke posities de stoel speelt, en per rij welke kaarten de stoel en de pub-houder al hebben gespeeld"""
        pi = PI[rel]; tr = ST.index(strain) - 1 if strain != 'N' else None; nt = (len(played) + 3) // 4; lead = [0] * (nt + 1); T = []; pos = []
        for t in range(nt):
            cs = played[4 * t:4 * t + 4]
            if len(cs) == 4: lead[t + 1] = (lead[t] + winner(cs, tr)) % 4
        holder = 3 if pi == 1 else 1; mine = []; X = {}; ownrm = {}; pubrm = {}
        for p in range(len(played)):
            t, j = divmod(p, 4)
            if (lead[t] + j) % 4 == pi and p > 0: pos.append(p)
        nrow = (pos[-1] // 4 + 1) if pos else 0; B = np.zeros((nrow, 298), np.float32); orm = np.zeros((nrow, 32), np.float32); prm = np.zeros((nrow, 32), np.float32)
        for t in range(nrow):
            B[t, 292] = level; B[t, 293 + ST.index(strain)] = 1
            if t:
                for j, c in enumerate(played[4 * t - 4:4 * t]): B[t, 64 + 32 * j + c32(c)] = 1
                B[t, 288 + lead[t - 1]] = 1
            for t2 in range(t):                                                      # eigen en zichtbare kaarten van eerdere slagen eraf
                for j, c in enumerate(played[4 * t2:4 * t2 + 4]):
                    w = (lead[t2] + j) % 4
                    if w == pi: orm[t, c32(c)] += 1
                    if w == holder: prm[t, c32(c)] += 1
            for j, c in enumerate(played[4 * t:4 * t + 4]):                          # deze slag: alleen wat voor mij ligt
                w = (lead[t] + j) % 4
                if w == pi: break
                if w == holder: prm[t, c32(c)] += 1
                B[t, 192 + (3 - (pi - w) % 4) * 32 + c32(c)] = 1
        return B, pos, orm, prm, lead
    def invoer(s, rel, own, pub, played, level, strain):
        """volledige invoer (T,298) voor een stoel (n=1), zoals Ben hem zelf bouwt; voor controle"""
        B, pos, orm, prm, ld = s.rows(rel, [int(c) for c in played], level, strain); B = B.copy(); B[:, :32] = hand32(own)[0] - orm; B[:, 32:64] = hand32(pub)[0] - prm; return B
    @torch.inference_mode()
    def logp(s, rel, own, played, level, strain, pub, lead=None, vloer=1e-3):
        played = [int(c) for c in played]; own = np.atleast_2d(np.asarray(own)); pub = np.atleast_2d(np.asarray(pub)); n = max(len(own), len(pub))
        B, pos, orm, prm, ld = s.rows(rel, played, level, strain); s.pos = pos; s.P = {}; out = np.zeros((n, 0), np.float32); cols = []
        if lead is not None and rel == 1:
            p, hh = s.lead_probs(own, *lead); c = c32(np.array([played[0]]))[0]; s.P[0] = p; cols.append(np.broadcast_to(np.log(vloer + (1 - vloer) * p[:, c]), (n,))); s.pos = [0] + pos
        if pos:
            nrow = len(B); h1 = hand32(own) if len(own) == n else np.repeat(hand32(own), n, 0); h2 = hand32(pub) if len(pub) == n else np.repeat(hand32(pub), n, 0)
            H1 = h1[:, None] - orm[None]; H2 = h2[:, None] - prm[None]; hv = torch.from_numpy(np.concatenate([H1, H2], 2).astype(np.float32))
            pr = s.speel(('lefty', 'dummy', 'righty', 'decl')[PI[rel]] + ('_nt' if strain == 'N' else '_suit'), torch.from_numpy(B), hv).numpy()
            for p in pos:
                t, j = divmod(p, 4); c = played[p]; lsu = played[4 * t] // 13 if j else None; m = H1[:, t] > 0
                if j: ok = (m[:, lsu * 8:lsu * 8 + 8].any(1)); m = np.where(ok[:, None], m & (np.arange(32) // 8 == lsu)[None], m)
                q = pr[:, t] * m; q = q / np.maximum(q.sum(1, keepdims=True), 1e-9); good = m[:, c32(np.array([c]))[0]] & (np.broadcast_to(own, (n, 13)) == c).any(1)
                s.P[p] = q; cols.append(np.where(good, np.log(vloer + (1 - vloer) * q[:, c32(np.array([c]))[0]]), np.log(vloer)))
        return np.stack(cols, 1).astype(np.float32) if cols else out
