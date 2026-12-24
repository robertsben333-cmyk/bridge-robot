"""kiest het biednet in torch dezelfde biedingen als Ben (naive) deed?"""
import torch, numpy as np; torch.set_num_threads(1)
from robot.bieding import Biednet; from robot.table import deal; from bench.speel import lees
from robot.player import calls_of
N=Biednet(); ok=n=0; P=[]
for i,g in lees('bench/uit','basis').items():
    if 'calls' not in g: continue
    v=g['vul']; v=(v in('NS','both'),v in('EW','both'))
    for s in range(4):
        h=np.zeros((1,52)); h[0,deal(i)[s]]=1; p,ids=N.kansen(calls_of(g['calls']),i%4,v,s,h)
        for t,b in enumerate(ids): ok+=p[0,t].argmax()==b; n+=1; P.append(p[0,t,b])
print(ok,n,np.quantile(P,[.01,.05,.1,.25,.5]))
