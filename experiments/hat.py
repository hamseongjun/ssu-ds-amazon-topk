# per-user ridge regression of CF scores on item content features: S_hat = S W F (F'WF+mu)^-1 F'
from common import *
import time
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl'); X=mat(a); di=np.asarray(X.sum(0)).ravel()
def std(F): F=F-F.mean(0); return F/(F.std(0)+1e-6)
F=np.hstack([std(np.load('ST.npy')),std(np.load('LSA512.npy')),np.ones((NI,1))]).astype(np.float32)
w=np.sqrt(di+1.0).astype(np.float32); FW=F*w[:,None]
Be=sp.load_npz('easeB_val.npz').tocsr(); Bc=sp.load_npz('ceaseB_val.npz').tocsr()
t=time.time()
for mu in [300.0,3000.0]:
    Ginv=np.linalg.inv(FW.T@F+mu*np.eye(F.shape[1],dtype=np.float32)).astype(np.float32)
    R=(Ginv@F.T).astype(np.float32)          # (d, NI)
    for name,B in [('ease',Be),('cease',Bc)]:
        gam=[0.5,1.0,2.0,1e6]; tops={g:[] for g in gam}; tops[0]=[]
        for s in range(0,NU,3000):
            xb=X[s:s+3000]; S=np.asarray((xb@B).toarray(),dtype=np.float32)
            H=(S@FW)@R
            sc=S.std(1,keepdims=True)+1e-9; hc=H.std(1,keepdims=True)+1e-9
            tops[0].append(topk_from_scores(S.copy(),xb))
            for g in gam: tops[g].append(topk_from_scores(S/sc+g*H/hc if g<1e5 else H.copy(),xb))
        print('mu',mu,name,'base',round(recall(np.vstack(tops[0]),b),5),' '.join('g%g=%.5f'%(g,recall(np.vstack(tops[g]),b)) for g in gam),round(time.time()-t),flush=True)
