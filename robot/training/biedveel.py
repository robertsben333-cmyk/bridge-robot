"""Ben biedt veel spellen: python biedveel.py deel minuten"""
import os,sys,time; sys.path.insert(0,'/root/rb')
from robotlab.robots import ben_env,bid_worker; ben_env.thread_env(False); import random
VB=[0,1,2,3,1,2,3,0,2,3,0,1,3,0,1,2]; k=int(sys.argv[1]); T=float(sys.argv[2])*60; ben=ben_env.load(ben_env.RobotConfig('/root/ben','naive',out_dir='/root/rb/ben')); t0=time.time(); n=0; f=open(f'/root/rb/veel{k}.txt','a')
i=1_000_000+k+(int(sys.argv[3]) if len(sys.argv)>3 else 0)
while time.time()-t0<T:
    r=random.Random(i); d=list(range(52)); r.shuffle(d); h=[sorted(d[a*13:a*13+13]) for a in range(4)]; v=VB[i%16]
    try: c=bid_worker.complete_auction(i%4,[],bid_worker.ben_robot(ben,[ben_env.hand_pbn(x) for x in h],i%4,(v in(1,3),v in(2,3)))); f.write(f"{i} {' '.join('P' if x=='PASS' else x for x in c)}\n"); n+=1
    except Exception as e: print(i,repr(e)[:100],flush=True)
    i+=2
    if n%2000==0: f.flush(); print(n,round(time.time()-t0),flush=True)
