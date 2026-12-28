import time, sys, os
t = time.time(); import torch, numpy as np; print('torch', torch.__version__, 'numpy', np.__version__, round(time.time() - t, 1), 's, threads', torch.get_num_threads())
print(torch.__config__.show())
for m in ('pandas', 'scipy.sparse', 'lightgbm', 'pydantic_core', 'fastapi', 'uvicorn', 'yaml', 'psutil'):
    try: x = __import__(m); print('ok', m, getattr(x, '__version__', ''))
    except Exception as e: print('BAD', m, type(e).__name__, e)
L = torch.nn.TransformerEncoderLayer(256, 8, 1024, batch_first=True); E = torch.nn.TransformerEncoder(L, 6).eval(); x = torch.randn(64, 60, 256)
with torch.inference_mode():
    E(x); t = time.time(); [E(x) for _ in range(5)]; print('transformer', round((time.time() - t) / 5, 3), 's a batch')
    a = torch.randn(1500, 1500); t = time.time(); [a @ a for _ in range(5)]; print('matmul 1500', round((time.time() - t) / 5, 3))
    q = torch.nn.LSTM(160, 256, 3); y = torch.randn(20, 64, 160); t = time.time(); q(y); print('lstm', round(time.time() - t, 3))
