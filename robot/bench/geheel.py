"""Netten met hele getallen (int8), zonder nieuwe training: hoeveel sneller, en kiest de robot nog dezelfde kaart?
  python -m bench.geheel meet VARIANT VAN TOT MAP K DEEL     python -m bench.geheel tel MAP     python -m bench.geheel zelf (alleen omzetten, willekeurige gewichten)
Drie keer dezelfde kaarten: 'gewoon', 'loting' (zelfde netten, ander toeval) en 'heel' (waardenet en handnet in hele getallen)."""
import glob, json, os, sys, tempfile, time
import numpy as np
def omzetten(net, vb, uit, map_):
    """-> functies fp32 en int8 op dezelfde invoer, via onnxruntime op een draad"""
    import torch, onnxruntime as ort; from onnxruntime.quantization import quantize_dynamic, QuantType
    torch.backends.mha.set_fastpath_enabled(False); f = os.path.join(map_, f'n{os.getpid()}.onnx'); inn = [f'x{j}' for j in range(len(vb))]
    torch.onnx.export(net, vb, f, input_names=inn, output_names=uit, dynamic_axes={k: {0: 'n'} for k in inn + uit}, opset_version=17, dynamo=False)
    g = f[:-5] + 'q.onnx'; quantize_dynamic(f, g, per_channel=True, reduce_range=True, weight_type=QuantType.QInt8); torch.backends.mha.set_fastpath_enabled(True); R = []
    for h in (f, g):
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1; s = ort.InferenceSession(h, o, providers=['CPUExecutionProvider'])
        R.append(lambda *x, s=s: [torch.from_numpy(y) for y in s.run(None, {k: v.float().numpy() for k, v in zip(inn, x)})])
    return R
if __name__ == '__main__' and sys.argv[1] == 'tel':
    D = [json.loads(l) for f in glob.glob(f'{sys.argv[2]}/geheel.*.jsonl') for l in open(f)]; I = [r for r in D if 'info' in r]; D = [r for r in D if 'i' in r]; print(len(D), 'borden')
    for r in I[:1]: print(r['info'])
    for v in ('loting', 'heel'): a = [x == y for r in D for x, y, q in zip(r['gewoon']['k'], r[v]['k'], r['vrij']) if q]; print(f'{v}: zelfde kaart als gewoon {np.mean(a):.1%} van {len(a)} echte keuzes')
    for v in ('gewoon', 'heel'): print(f"{v}: waardenet {np.mean([r[v]['w'] for r in D]):.2f} s, handnet {np.mean([r[v]['h'] for r in D]):.2f} s, alles {np.mean([r[v]['t'] for r in D]):.1f} s per bord")
    for n in ('waardenet', 'handnet'): print(n, 'tijd per rij in ms (gewoon, onnx, heel):', *(f'{np.mean([r[n][j] for r in I]):.3f}' for j in range(3)), ' grootste gemiddelde afwijking heel:', max(r[n][3] for r in I))
    sys.exit()
if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'; os.environ['RDD_MSOLVER_THREADS'] = '1'
    import torch; torch.set_num_threads(1)
    from robot import handnet as HN
    class Blok(torch.nn.Module):
        def __init__(s, n): super().__init__(); s.bl, s.ln = n.bl, n.ln
        def forward(s, h):
            for b in s.bl: h = h + b(h)
            return s.ln(h)
    if sys.argv[1] == 'zelf':
        sys.path[:0] = ['motor', 'motor/rdd/_shim', 'motor/rdd/_vendor']; from rdd._vendor import rdd_play as RP; m = tempfile.mkdtemp(); n = RP.Net(200, 90, 384, 6, 4, False).eval(); [p.data.add_(torch.randn_like(p) * .02) for p in n.parameters()]; x = (torch.randn(50, 4, 200), torch.randn(50, 90)); a, b = omzetten(n, x, ['r', 'p'], m)
        with torch.inference_mode(): y = n(*x); print([float((p - q).abs().max()) for p, q in zip(y, a(*x))], [float((p - q).abs().max()) for p, q in zip(y, b(*x))])
        h = HN.HandNet().eval(); B = Blok(h); x = (torch.randn(500, 768),); a, b = omzetten(B, x, ['r'], m)
        with torch.inference_mode(): y = B(*x); print(float((y - a(*x)[0]).abs().max()), float((y - b(*x)[0]).abs().max()))
        sys.exit()
    v, a, b, m, k, d = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
    from bench import varianten; from bench.speel import bieding, lees; from robot.player import Board, SEATS, CARDS; from robot.table import deal
    P = varianten.speler(v); N = P.net.net; f0 = N.forward; e0 = HN.HandNet.enc; vang = {}
    def zie(xs, xc, *r): vang.setdefault('w', (xs.clone(), xc.clone())); return f0(xs, xc, *r)
    def enc0(s, tok): vang.setdefault('h', s.emb(tok).clone()); return e0(s, tok)
    N.forward = zie; HN.HandNet.enc = enc0; varianten.warm(P); N.forward = f0; HN.HandNet.enc = e0; BL = Blok(P.hn)
    wx = tuple(x[:200] for x in vang['w']); hx = (vang['h'].repeat(400 // len(vang['h']) + 1, 1)[:400],); wF, wQ = omzetten(N, wx, ['r', 'p'], m); hF, hQ = omzetten(BL, hx, ['r'], m); info = {}
    with torch.inference_mode():
        for naam, x, F in (('waardenet', wx, (N, wF, wQ)), ('handnet', hx, (BL, hF, hQ))):
            T = []; Y = []
            for f in F: f(*x); t = time.perf_counter(); [f(*x) for _ in range(5)]; T.append((time.perf_counter() - t) / 5 / len(x[0]) * 1000); y = f(*x); Y.append((y[0] if isinstance(y, (tuple, list)) else y).float())
            info[naam] = T + [float((Y[0] - Y[2]).abs().mean())]
    uit = open(f'{m}/geheel.{d}.jsonl', 'w'); print(json.dumps(dict(info=f"{sum(p.numel() for p in N.parameters()) / 1e6:.1f} miljoen getallen in het waardenet, {sum(p.numel() for p in BL.parameters()) / 1e6:.1f} in de lagen van het handnet; onderdelen {len(wx[0])} rijen", **info)), file=uit, flush=True)
    K = {}
    def klok(f, n):
        def g(*x):
            t = time.perf_counter(); y = f(*x); K[n] = K.get(n, 0) + time.perf_counter() - t; return y
        return g
    G = bieding(m); D = lees(m, 'oud')
    for i in range(a + d, b, k):
        g, r = G.get(i), D.get(i)
        if not g or not r or 'RB' not in r or not any(c not in ('PASS', 'X', 'XX') for c in g['calls']): continue
        H = {SEATS[x]: [CARDS[c] for c in h] for x, h in enumerate(deal(i))}; pl = [r['RB'][1][j:j + 2] for j in range(0, len(r['RB'][1]), 2)]; rij = dict(i=i, vrij=[])
        for naam in ('gewoon', 'loting', 'heel'):
            hl = naam == 'heel'; N.forward = klok(wQ if hl else f0, 'w'); HN.HandNet.enc = klok((lambda s, tok: hQ(s.emb(tok))[0]) if hl else e0, 'h')
            B = Board(SEATS[i % 4], g['vul'], g['calls'], 'IMPs', 'ben'); du = P.R.PARTNER[B.dec]; se = P.R.history_seats(pl, P.R.LHO[B.dec], B.trump)[0]; P.pool = {}; K.clear(); S = []; t = time.perf_counter()
            for p in range(len(pl)):
                z = [i, p, int(naam == 'loting')]; q = int(np.random.SeedSequence(z).generate_state(1)[0]); P.gen.manual_seed(q); P.rng = np.random.default_rng(q); w = B.dec if se[p] in (B.dec, du) else se[p]
                c, nf = P.card(B, {w: H[w], du: H[du]}, pl[:p]) if p else P.lead(B, H[se[0]]); S.append(c)
                if naam == 'gewoon': rij['vrij'].append(len(nf.get('options') or []) > 1)
            rij[naam] = dict(k=S, t=time.perf_counter() - t, w=K.get('w', 0), h=K.get('h', 0))
        print(json.dumps(rij), file=uit, flush=True)
