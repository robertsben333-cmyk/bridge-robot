"""Hoe waarschijnlijk is de bieding bij een hand? Het biednet van Ben (GIB-kaart), in torch en zonder TensorFlow.

De robot kent zo het systeem waarin geboden is, zoals een speler aan tafel de systeemkaart van de tegenpartij kent en zijn eigen
systeem. biednet_ben.npz bevat de gewichten van GIB-BBO-8742 (bench/gpu/export_bidder.py)."""
import os
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ST = 'CDHSN'
def bid_id(c): return 2 if c == 'P' else 3 if c == 'X' else 4 if c == 'XX' else 5 + (int(c[0]) - 1) * 5 + ST.index(c[1])
class Biednet:
    def __init__(s, path=os.path.join(HERE, 'biednet_ben.npz')):
        z = np.load(path); L = {}
        for k in z.files:
            if k[0].isdigit(): i, n, j = k.split('_'); L.setdefault((int(i), n), {})[int(j)] = torch.from_numpy(z[k].astype(np.float32))
        s.L = []; eps = float(z['eps'])
        for (i, n), w in sorted(L.items()):
            if n == 'LSTM': s.L.append(('lstm', w[0], w[1], w[2]))
            elif n == 'BatchNormalization': g = w[0] / torch.sqrt(w[3] + eps); s.L.append(('bn', g, w[1] - w[2] * g))
            else: s.L.append(('uit', w[0], w[1]))
        s.dt = torch.bfloat16 if torch.backends.cpu.get_cpu_capability() == 'AVX512' else torch.float32
    @torch.inference_mode()
    def net(s, x):
        x = torch.from_numpy(x); d = s.dt
        for l in s.L:
            if l[0] == 'lstm':
                _, W, U, b = l; B, T = x.shape[:2]; h = c = torch.zeros(B, U.shape[0]); out = []; xw = (x.reshape(B * T, -1).to(d) @ W.to(d)).float().view(B, T, -1) + b; U = U.to(d)
                for t in range(T): i, f, g, o = (xw[:, t] + (h.to(d) @ U).float()).chunk(4, 1); c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g); h = torch.sigmoid(o) * torch.tanh(c); out.append(h)
                x = torch.stack(out, 1)
            elif l[0] == 'bn': x = x * l[1] + l[2]
            else: return torch.softmax(x @ l[1] + l[2], -1).numpy()
    def kansen(s, calls, dealer, vul, seat, hands):
        """hands (n,52) 0/1; geeft (n, beurten, 40) kansen en de id's van wat seat (0..3) bood. vul: (NZ, OW)"""
        a = [0] * dealer + [bid_id(c) for c in calls]; T = [i for i in range(seat, len(a), 4) if i >= dealer]; n = len(hands); g = lambda i: a[i] if i >= 0 else 0
        X = np.zeros((n, len(T), 193), np.float32); X[:, :, :2] = 1; X[:, :, 2] = vul[seat % 2]; X[:, :, 3] = vul[1 - seat % 2]; h = hands.reshape(n, 4, 13).astype(np.float32); hcp = (h[:, :, :4] @ np.array([4, 3, 2, 1], np.float32)).sum(1)
        X[:, :, 4] = ((hcp - 10) / 4)[:, None]; X[:, :, 5:9] = ((h.sum(2) - 3.25) / 1.75)[:, None]; k = np.concatenate([h[:, :, :5], h[:, :, 5:].sum(2, keepdims=True)], 2); X[:, :, 9:33] = k.reshape(n, 1, 24)
        for t, i in enumerate(T):
            for j, q in enumerate((4, 3, 2, 1)): X[:, t, 33 + 40 * j + g(i - q)] = 1
        return s.net(X), [a[i] for i in T]
    def logp(s, calls, dealer, vul, seat, hands, macht=1.0, vloer=.01):
        """som van log-kansen van de biedingen van seat. macht > 1: Ben biedt zijn hoogste kans, dus scherper dan de kansen zelf"""
        P, ids = s.kansen(calls, dealer, vul, seat, hands); out = np.zeros(len(hands))
        for t, b in enumerate(ids): q = P[:, t] ** macht; out += np.log(vloer + (1 - vloer) * q[:, b] / q.sum(1))
        return out
