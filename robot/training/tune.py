import pickle,sys,glob,numpy as np; sys.path.insert(0,'/root/rb')
IMP=np.array([15,45,85,125,165,215,265,315,365,425,495,595,745,895,1095,1295,1495,1745,1995,2245,2495,2995,3495,3995]); imps=lambda d:np.sign(d)*np.searchsorted(IMP,np.abs(d),side='right')
Q=[q for f in glob.glob('/root/rb/bank?.pkl') for q in pickle.load(open(f,'rb'))]
def util(T,w,pts):
    datum=(np.einsum('cnt,n->t',T,w)/len(T))@pts; return np.einsum('cnt,t,n->c',T,imps(pts-datum),w)
rng=np.random.default_rng(0)
for q in Q:
    s=1 if q['decl'] else -1; pts=q['pts']; T=q['T'].astype(float); w=q['w']; E=np.eye(14)[np.clip(q['dd'],0,13)]; r=np.array(q['real']); best=(s*r).max()
    q['trk']=best-s*r; q['imp']=imps(s*(pts[int(s*best)]-pts[r]))*1.0; q['mtrk']=best-s*q['mens']; q['mimp']=float(imps(s*(pts[int(s*best)]-pts[q['mens']]))); q['s']=s
    q['vk']=s*util(T,w,pts); q['du']=s*util(E,w,pts); q['vt']=s*np.einsum('cnt,t,n->c',T,np.arange(14.),w); q['dt']=s*(q['dd']@w); q['lh']=np.log(np.clip(q['hum'],2e-3,1)); q['pm']=s*np.einsum('cnt,n->c',T[:,:,q['need']:],w)
    for n in(12,24,48):
        i=np.arange(len(w)); p=rng.permutation(len(w))[:max(3,int(n*len(w)/96))]; q[f'vk{n}']=s*util(T[:,p],w[p]/w[p].sum(),pts)
def ev(G,f):
    a=np.array([ (q['trk'][k],q['imp'][k]) for q in G for k in [int(np.argmax(f(q)))]]); return a
def show(G,naam):
    M=np.array([(q['mtrk'],q['mimp']) for q in G]); print(f'\n{naam} n={len(G)} mens slagen {M[:,0].mean():.3f} imp {M[:,1].mean():.3f}'); base=ev(G,lambda q:q['vk'])
    R={'vk':lambda q:q['vk'],'vk12':lambda q:q['vk12'],'vk24':lambda q:q['vk24'],'vk48':lambda q:q['vk48'],'vk slagen':lambda q:q['vt'],'vk maken':lambda q:q['pm'],'dd imp':lambda q:q['du'],'dd slagen':lambda q:q['dt'],'mensen':lambda q:q['lh']}
    for l in(.05,.1,.2,.4): R[f'vk+{l}h']=lambda q,l=l:q['vk']+l*q['lh']
    for l in(.25,.5,1.): R[f'vk+{l}dd']=lambda q,l=l:q['vk']+l*q['du']
    for l in(.3,1.,2.): R[f'vk+{l}slag']=lambda q,l=l:q['vk']+l*q['vt']
    R['alles']=lambda q:q['vk']+.5*q['du']+.5*q['vt']+.1*q['lh']
    for k,f in R.items():
        a=ev(G,f); d=a-base; se=d.std(0)/len(G)**.5; print(f'{k:12s} slagen {a[:,0].mean():.3f}  imp {a[:,1].mean():.3f}   t.o.v. vk {d[:,0].mean():+.3f}({se[0]:.3f}) {d[:,1].mean():+.3f}({se[1]:.3f})')
if __name__=='__main__':
    show([q for q in Q if q['decl']],'LEIDER'); show([q for q in Q if not q['decl'] and q['p']],'TEGENSPEL'); show([q for q in Q if q['p']==0],'UITKOMST')
