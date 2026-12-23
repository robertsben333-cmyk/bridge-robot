"""Na de uitkomst: het gemiddelde van v10.3 en Vkaart (sinds 22 december 2026 Vkaart 4, zonder DD per kaart: dat scheelt
hier niets meetbaars, 0,0754 tegen 0,0753, en kost een oplossing per uitkomst; met Vkaart 3 was het ook 0,0755).

v10.3 geeft per uitkomst een verdeling rond de DD-slagen na die uitkomst (h_cond); Vkaart 3 geeft dezelfde soort
verdeling voor de stand na de eerste kaart. De twee maken deels andere fouten. Gemeten op toetsspellen (review van
21 december 2026, C1): Brier 0,0894 en 0,0895 los, 0,0882 samen. Voor de uitkomst hielp middelen met Vkaart 3 niet;
met Vkaart 4 wel (22 december 2026, 9.000 vugraph-tafels buiten de training: 0,0856 v10.3, 0,0853 Vkaart 4, 0,0841
samen, winst 0,0014, se 0,0003), dus sindsdien middelt before() ook P. RDD_NO_MIDDEL=voor zet alleen dat uit.

Beide modellen lezen dezelfde spelkenmerken (S, C uit Model.featurize), dus Vkaart kost alleen het netwerk zelf.
Zonder Vkaart 3 of 4 (grp in weights/vkaart.json) of met RDD_NO_MIDDEL=1 blijft de verdeling die van v10.3."""
import os
import numpy as np

W = 0.5            # gewicht van Vkaart, na en voor de uitkomst


def network(m):
    """Vkaart 3 als die bij model m past, anders None. Een ontbrekend bestand is geen fout: dan rekent v10.3 alleen."""
    if os.environ.get('RDD_NO_MIDDEL') not in (None, '', '0', 'voor') or not getattr(m, 'grp', 0) or not m.lead_mix or m.recal is not None:
        return None
    from . import options as O
    try:
        net, _ = O.load()
    except FileNotFoundError:
        return None
    c = O._loaded[1] if O._loaded else None
    if not c or not c.get('grp') or net.auction or getattr(net, 'base', None) != (m.din + 52, m.dc + 11) and (
            getattr(net, 'vk4', False) or net.suit[0].in_features != m.din + 52 or net.ctx[0].in_features != m.dc + 11):
        return None
    return net


def vkaart_after_lead(net, S, C, ddl, need, rows, cards, batch=2048):
    """Vkaart's verdeling (len(rows), 7) rond de DD na de uitkomst: rij rows[i] na kaart cards[i] (0-51, schoppen A eerst)."""
    import torch, torch.nn.functional as Fn
    out = []
    with torch.no_grad():
        for b in range(0, len(rows), batch):
            r, c = rows[b:b + batch], cards[b:b + batch]; n = len(r); q = np.arange(n)
            X = np.zeros((n, 4, 52), np.float32)                # zoals rdd_play.state_inputs met een kaart gespeeld
            su, rk = c // 13, c % 13
            X[q, su, rk] = 1; X[q, su, 13 + rk] = 1 / 13; X[q, su, 26 + rk] = 1; X[q, su, 39 + rk] = 1
            dd = ddl[r, c].astype(np.float32); z = np.zeros(n, np.float32)
            ex = np.stack([z, z + 1 / 3, z, z, dd / 13, (dd - need[r]) / 3, z, z, z, z + 1, z], 1)      # dummy (2) is aan de beurt
            res, _ = net(torch.from_numpy(np.concatenate([S[r], X], 2).astype(np.float32)), torch.from_numpy(np.concatenate([C[r], ex], 1).astype(np.float32)))
            out.append(Fn.softmax(res, -1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 7), np.float32)


def mix(m, S, C, Q, held, ddl, need, card=None):
    """Q (n, 52, 7) met voor elke uitkomst het gemiddelde; card: alleen deze uitkomst (sneller). Geeft (Q, gemiddeld?)."""
    net = network(m)
    if net is None:
        return Q, False
    ok = held & (ddl >= 0)
    if card is not None:
        ok = ok & (np.arange(52) == card)
    rows, cards = np.where(ok)
    if not len(rows):
        return Q, False
    Q = Q.copy(); Q[rows, cards] = (1 - W) * Q[rows, cards] + W * vkaart_after_lead(net, S, C, ddl, need, rows, cards)
    return Q, True


def before(m, S, C, P, held, ddl, dd, need, batch=1024):
    """P (n, 7) voor de uitkomst, gemiddeld met Vkaart 4. Geeft (P, gemiddeld?). De DD-kosten van elke uitkomst staan al
    in de uitkomsttabel (ddl), dus dit vraagt geen extra oplossingen."""
    net = None if os.environ.get('RDD_NO_MIDDEL') == 'voor' else network(m)
    if net is None or not getattr(net, 'vk4', False) or not len(P):
        return P, False
    import torch, torch.nn.functional as Fn
    n = len(P); dd = np.asarray(dd, np.float32); need = np.asarray(need, np.float32); z = np.zeros(n, np.float32)
    ex = np.stack([z, z, z, z, dd / 13, (dd - need) / 3, z + 1, z, z + 1, z, z], 1)        # nog niets gespeeld, uitkomer (1) aan de beurt
    ok = held & (ddl >= 0); low = np.where(ok, ddl, 99).min(1)[:, None]
    cost = np.where(ok, 1 + np.minimum(ddl - low, 3), 0).astype(np.float32)
    out = []
    with torch.no_grad():
        for b in range(0, n, batch):
            s = slice(b, b + batch); xs = np.concatenate([S[s], np.zeros((len(S[s]), 4, 52), np.float32)], 2).astype(np.float32)
            res, _ = net(torch.from_numpy(xs), torch.from_numpy(np.concatenate([C[s], ex[s]], 1).astype(np.float32)), cost[s])
            out.append(Fn.softmax(res, -1).numpy())
    return (1 - W) * P + W * np.concatenate(out), True


NAME = 'v10.3 + Vkaart 4 (gemiddelde)'
