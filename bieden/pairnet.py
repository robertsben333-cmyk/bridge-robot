"""Tricks for declarer from declarer's and dummy's cards alone (averaged over the unseen hands). python pairnet.py train SECONDS"""
import sys, time, glob, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__))
class Net(nn.Module):
    def __init__(s, d=128):
        super().__init__(); s.phi = nn.Sequential(nn.Linear(28, d), nn.GELU(), nn.Linear(d, d), nn.GELU()); s.a = nn.Linear(d, d); s.b = nn.Linear(d, d)
        s.mix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        s.tr = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 14)); s.nt = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 14))
    def forward(s, D, U):                      # (n,52) declarer, dummy -> logits (n,5,14) for S,H,D,C,N
        x = torch.stack([D.view(-1, 4, 13), U.view(-1, 4, 13)], 2).flatten(2); L = torch.stack([D.view(-1, 4, 13).sum(2), U.view(-1, 4, 13).sum(2)], 2) / 4
        e = s.phi(torch.cat([x, L], 2)); g = s.a(e).sum(1); e2 = s.mix(torch.cat([e, g[:, None].expand_as(e) / 4], 2)); G = s.b(e2).sum(1); M = e2.max(1).values
        t = s.tr(torch.cat([e2, (G[:, None]).expand(-1, 4, -1), e], 2)); return torch.cat([t, s.nt(torch.cat([G, M], 1))[:, None]], 1)
def data(files):
    A = []
    for f in files:
        z = np.load(f); own, dd = z['own'], z['dd']
        for d in range(4): A.append(((own == d), (own == (d + 2) % 4), dd[:, d]))
    return [torch.from_numpy(np.concatenate([a[i] for a in A]).astype(np.float32 if i < 2 else np.int64)) for i in range(3)]
def train(sec, thr=3):
    torch.set_num_threads(thr); fs = sorted(glob.glob(HERE + '/data/r*.npz')); te = data(fs[:1]); tr = data(fs[1:]); n = len(tr[0]); print(len(fs), n, flush=True)
    m = Net(); p = HERE + '/pair.pt'
    if os.path.exists(p): m.load_state_dict(torch.load(p))
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.02); t0 = time.time(); k = 0
    while time.time() - t0 < sec:
        fr = (time.time() - t0) / sec
        for g in opt.param_groups: g['lr'] = 2e-3 * min(1, k / 200 + .05) * (1 - fr) + 2e-5
        i = torch.randint(0, n, (512,)); q = torch.randperm(4); D = tr[0][i].view(-1, 4, 13)[:, q].flatten(1); U = tr[1][i].view(-1, 4, 13)[:, q].flatten(1); y = tr[2][i][:, torch.cat([q, torch.tensor([4])])]
        loss = Fn.cross_entropy(m(D, U).flatten(0, 1), y.flatten()); opt.zero_grad(); loss.backward(); opt.step(); k += 1
    with torch.no_grad():
        lo = m(te[0], te[1]); P = lo.softmax(-1); E = (P * torch.arange(14)).sum(-1); print('steps', k, 'train', round(loss.item(), 3), 'test CE', round(Fn.cross_entropy(lo.flatten(0, 1), te[2].flatten()).item(), 4), 'RMSE', ((E - te[2]) ** 2).mean(0).sqrt().numpy().round(3), 'bias', (E - te[2]).mean(0).numpy().round(3))
    torch.save(m.state_dict(), p)
class Pair:
    def __init__(s): s.m = Net(); s.m.load_state_dict(torch.load(os.environ.get('PAIR', HERE + '/pair.pt'))); s.m.eval()
    @torch.inference_mode()
    def __call__(s, D, U): return s.m(torch.from_numpy(np.asarray(D, np.float32)), torch.from_numpy(np.asarray(U, np.float32))).softmax(-1).numpy()
if __name__ == '__main__': train(float(sys.argv[2]))
