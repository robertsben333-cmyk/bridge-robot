import os,sys,time; sys.path.insert(0,os.getcwd()); os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from robot.player import *; from robot import snel; import importlib
E=importlib.import_module('rdd.engine'); from rdd import bidfreq as BF; CF=E._CF3; O._rdd_play()
rng=np.random.default_rng(1); T=BF.table(); keys=[k for k in T['ix']][:4000]; o1,o2=CF._expect,BF._expect_w; cs=[]
for q in range(60):
    k=2+q%2; unk=np.sort(rng.permutation(52)[:13*k]); ky=[keys[rng.integers(len(keys))] for _ in range(k)]
    lo=[]; bx=[]
    for x in ky:
        a,z=BF.own_box(x); l,h=CF.FREE_LO.copy(),CF.FREE_HI.copy(); l[:5],h[:5]=a,z; bx.append((l,h))
    cs.append((unk,k,bx,[(x,BF.row(x)) for x in ky]))
A=[]; t=time.time()
for u,k,b,f in cs: A.append((o1(np.random.default_rng(0),u,k,b,2000),o2(CF,np.random.default_rng(0),u,k,[None]*k,f,2000)))
t1=time.time()-t; snel.zet(CF,BF); CF._expect(np.random.default_rng(0),*cs[0][:3],2000); t=time.time(); Bb=[]
for u,k,b,f in cs: Bb.append((CF._expect(np.random.default_rng(0),u,k,b,2000),BF._expect_w(CF,np.random.default_rng(0),u,k,[None]*k,f,2000)))
print('tijd',t1,time.time()-t)
for j in (0,1):
    d=[np.abs(a[j][0]-b[j][0]).mean() for a,b in zip(A,Bb) if a[j] is not None and b[j] is not None and not (j==0 and (np.isnan(a[0][3]) or np.isnan(b[0][3])))]; e=[np.abs(a[j][1]-b[j][1]).mean() for a,b in zip(A,Bb) if a[j] is not None and b[j] is not None]
    print('verschil lengte',np.mean(d),'punten',np.mean(e), len(d))
print([ (round(float(a[0][3]),3),round(float(b[0][3]),3)) for a,b in zip(A,Bb)][:8])
