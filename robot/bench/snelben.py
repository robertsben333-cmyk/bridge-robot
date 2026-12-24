"""Ben sneller, zelfde kaarten: het biednetwerk (3 LSTM-lagen, twee derde van Bens speeltijd) in torch in plaats van TensorFlow."""
import numpy as np, torch
class Snel:
    def __init__(s, bd, dt=torch.float32):
        s.bd, s.dt, L = bd, dt, []; s.alert = bd.alert_supported; ok = True
        for l in bd.model.layers:
            n = type(l).__name__; w = [torch.tensor(np.asarray(x, np.float32)) for x in l.get_weights()]
            if n == 'LSTM': assert l.activation.__name__ == 'tanh' and l.recurrent_activation.__name__ == 'sigmoid' and l.return_sequences; L.append(('lstm', w))
            elif n == 'BatchNormalization': L.append(('bn', w[0] / torch.sqrt(w[3] + l.epsilon), w[2] * w[0] / torch.sqrt(w[3] + l.epsilon), w[1]))
            elif n in ('InputLayer', 'Dropout'): pass
            elif n == 'TimeDistributed': L.append(('uit', w, l.layer.activation.__name__))
            else: raise ValueError(n)
        s.L = L
    @torch.inference_mode()
    def __call__(s, x):
        x = torch.from_numpy(np.asarray(x, np.float32)); al = None
        for l in s.L:
            if l[0] == 'lstm':
                W, U, b = l[1]; u = U.shape[0]; B, T = x.shape[:2]; h = torch.zeros(B, u); c = torch.zeros(B, u); out = []
                xw = (x.reshape(B * T, -1).to(s.dt) @ W.to(s.dt)).float().view(B, T, -1) + b; Ud = U.to(s.dt)
                for t in range(T):
                    z = xw[:, t] + (h.to(s.dt) @ Ud).float(); i, f, g, o = z.split(u, 1); c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g); h = torch.sigmoid(o) * torch.tanh(c); out.append(h)
                x = torch.stack(out, 1)
            elif l[0] == 'bn': x = x * l[1] - l[2] + l[3]
            else: y = x @ l[1][0] + l[1][1]; y = {'softmax': lambda y: torch.softmax(y, -1), 'sigmoid': torch.sigmoid, 'linear': lambda y: y}[l[2]](y); return y.numpy()
def zet(ben, dt=torch.float32):
    m = ben.models; seen = {}
    for n in ('bidder_model', 'opponent_model'):
        b = getattr(m, n)
        if b is None or b.alert_supported: continue
        if id(b) not in seen:
            f = Snel(b, dt); f0 = b.pred_fun_seq; al = f0(np.zeros((1,) + (1, b.model.input_shape[-1]), np.float16))[1]; ty = f0(np.zeros((1, 1, b.model.input_shape[-1]), np.float16))[0].dtype
            b.pred_fun_seq = lambda x, f=f, al=al, ty=ty: (f(x).astype(ty), al); seen[id(b)] = 1
if __name__ == '__main__':
    import os, sys, time; sys.path.insert(0, os.getcwd()); torch.set_num_threads(1)
    from robot.table import *; ben_env.thread_env(False); M = os.path.abspath('bench/uit'); ben = load_ben('ref', M + '/ben_conf'); b = ben.models.bidder_model; r = np.random.default_rng(0); x = (r.random((1200, 5, 193)) < .2).astype(np.float16)
    print(b.alert_supported, [type(l).__name__ for l in b.model.layers], b.model.dtype_policy); b.pred_fun_seq(x); t = time.time(); y, a = b.pred_fun_seq(x); print('tf', time.time() - t, y.dtype, a)
    for dt in (torch.float32, torch.bfloat16):
        f = Snel(b, dt); f(x); t = time.time(); z = f(x); print(dt, time.time() - t, 'verschil', np.abs(z - y).max())
