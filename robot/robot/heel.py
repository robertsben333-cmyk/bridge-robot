"""Vkaart en de lagen van HandNet met hele getallen (int8) via onnxruntime: ongeveer 19% minder rekentijd per bord, zonder nieuwe training
(bench.geheel van de tak claude/project-thread-5cix9u). Vraagt de pakketten onnx en onnxscript. Doe dit voordat de processen splitsen."""
import os, tempfile
import torch
def omzetten(net, vb, uit):
    """-> functie die net op dezelfde invoer nabootst, op een draad"""
    import onnxruntime as ort; from onnxruntime.quantization import quantize_dynamic, QuantType
    torch.backends.mha.set_fastpath_enabled(False); f = os.path.join(tempfile.mkdtemp(), 'n.onnx'); g = f + 'q'; inn = [f'x{j}' for j in range(len(vb))]
    torch.onnx.export(net, vb, f, input_names=inn, output_names=uit, dynamic_axes={k: {0: 'n'} for k in inn + uit}, opset_version=17, dynamo=False)
    quantize_dynamic(f, g, per_channel=True, reduce_range=True, weight_type=QuantType.QInt8); torch.backends.mha.set_fastpath_enabled(True)
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1; s = ort.InferenceSession(g, o, providers=['CPUExecutionProvider'])
    return lambda *x: [torch.from_numpy(y) for y in s.run(None, {k: v.float().numpy() for k, v in zip(inn, x)})]
class Blok(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.bl, s.ln = n.bl, n.ln
    def forward(s, h):
        for b in s.bl: h = h + b(h)
        return s.ln(h)
def zet(P, proef):
    """proef(): laat P een paar kaarten spelen, om echte invoer als voorbeeld te hebben; daarna rekent P met int8"""
    N, H = P.net.net, P.hn; f0 = N.forward; e0 = H.enc; vang = {}
    def zie(xs, xc, *r): vang.setdefault('w', (xs.clone(), xc.clone())); return f0(xs, xc, *r)
    def enc(tok): vang.setdefault('h', H.emb(tok).clone()); return e0(tok)
    N.forward = zie; H.enc = enc; proef(); N.forward = f0; H.enc = e0
    w = omzetten(N, tuple(x[:200].contiguous() for x in vang['w']), ['r', 'p']); h = omzetten(Blok(H), (vang['h'].repeat(8, 1),), ['r'])
    def som(xs, xc, *r): return tuple(w(xs, xc))
    N.forward = som; H.enc = lambda tok: h(H.emb(tok))[0]; proef()
