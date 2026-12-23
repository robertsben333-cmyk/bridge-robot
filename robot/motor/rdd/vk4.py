"""Vkaart 4 behind the call that Vkaart 3 has: net(xs, xc) with the inputs of rdd_play.state_inputs.

Vkaart 4 (Modal, 22 Dec 2026, rdd/kaggle/vkaart4) reads three things more:
  * per suit the double dummy cost of every legal card of the player to move (26 columns after the play columns), and in
    the context whether that is known, the share of safe cards and the number of legal cards;
  * the strength of declarer's side and of the defenders (3 columns after the field level).
cost: (n, 52) with 0 = not legal, 1 = best, 2 = costs 1 trick, 3 = 2 tricks, 4 = 3 or more. Without it the model runs as
in the 10% of the training positions that had none: a little less exact (Brier 0.0497 against 0.0485)."""
import json, os
import numpy as np

SIDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'side_levels.json')
_S = None


def side_input():
    """(declarer, defenders, known) as in training: the strength in tricks at the level of each side, times 5."""
    global _S
    from . import level as LV
    if LV.CURRENT is None:
        return (0.0, 0.0, 0.0)
    if _S is None:
        _S = json.load(open(SIDE))['levels']
    d, f = (float(np.interp(x, range(11), _S)) * 5 for x in LV.CURRENT)
    return (d, f, 1.0)


def cost_rows(tricks, CI):
    """dds.solve results ({card: tricks for the side to move}, every legal card) -> cost (n, 52)."""
    out = np.zeros((len(tricks), 52), np.float32)
    for i, r in enumerate(tricks):
        if r:
            b = max(r.values())
            for c, v in r.items(): out[i, CI[c]] = 1 + min(b - v, 3)
    return out


class Net4:
    auction = False
    vk4 = True

    def __init__(self, net):
        self.net = net
        self.base = (net.suit[0].in_features - 26, net.ctx[0].in_features - 6)       # what Vkaart 3 would read

    def __call__(self, xs, xc, cost=None):
        import torch
        n = len(xs); side = torch.tensor([side_input()], dtype=torch.float32).expand(n, 3)
        if cost is None:
            cf = torch.zeros((n, 4, 26)); h = torch.zeros((n, 3))
        else:
            co = torch.as_tensor(np.asarray(cost, np.float32)); has = (co > 0).any(1).float()
            cf = torch.stack([(co > 0).float(), (co - 1).clamp(min=0) / 3], 1).reshape(n, 2, 4, 13).transpose(1, 2).reshape(n, 4, 26)
            nl = (co > 0).sum(1).clamp(min=1).float(); safe = (co == 1).sum(1).float() / nl
            h = torch.stack([has, safe * has, nl / 13 * has], 1)
        k = xc.shape[1] - 11                                                          # the 11 play columns stay last but three
        return self.net(torch.cat([xs, cf], 2), torch.cat([xc[:, :k], side, xc[:, k:], h], 1))


def call(net, xs, xc, cost=None):
    """net(xs, xc) for any model without the auction as input; only Vkaart 4 gets the cost."""
    return net(xs, xc, cost) if cost is not None and getattr(net, 'vk4', False) else net(xs, xc)
