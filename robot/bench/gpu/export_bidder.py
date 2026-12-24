"""WSL: biednetwerk van Ben -> npz met gewichten"""
import os,sys; sys.path.insert(0,os.getcwd()); import numpy as np
from robot.table import *; ben_env.thread_env(False); M=os.path.abspath('bench/uit'); ben=load_ben('ref',M+'/ben_conf'); b=ben.models.bidder_model; d={}; print(ben.models.opponent_model is b, ben.models.opponent_model.model_path==b.model_path)
for i,l in enumerate(b.model.layers):
    for j,w in enumerate(l.get_weights()): d[f'{i}_{type(l).__name__}_{j}']=np.asarray(w,np.float32)
r=np.random.default_rng(0); x=(r.random((1200,5,193))<.2).astype(np.float16); d['x']=x.astype(np.float32); d['y']=b.pred_fun_seq(x)[0]; d['eps']=np.float32(b.model.layers[3].epsilon); np.savez(M+'/../gpu/bidder.npz',**d); print({k:v.shape for k,v in d.items()}, b.model.layers[-1].layer.activation.__name__)
