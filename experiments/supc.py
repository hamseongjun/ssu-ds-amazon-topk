# supervised content -> CF embedding (ridge). Does a learned projection beat raw cosine?
from common import *
import time
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl'); X=mat(a); di=np.asarray(X.sum(0)).ravel(); du=np.asarray(X.sum(1)).ravel()
m=pd.read_pickle('meta.pkl'); t=time.time()
txt=(m.title+' '+m.store+' '+m.cats.apply(lambda c:' '.join(c[1:]))).values
T=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True).fit_transform(txt).astype(np.float32)
L=TruncatedSVD(512,random_state=0,n_iter=3).fit_transform(T).astype(np.float32); np.save('LSA512.npy',L)
ST=np.load('ST.npy')
def std(F): F=F-F.mean(0); return F/(F.std(0)+1e-6)
F=np.hstack([std(ST),std(L)]).astype(np.float32); F=np.hstack([F,np.ones((NI,1),np.float32)]); print('F',F.shape,time.time()-t,flush=True)
Rn=sp.diags((1/np.sqrt(np.maximum(du,1))).astype(np.float32))@X@sp.diags((1/np.sqrt(np.maximum(di,1))).astype(np.float32))
dsq=np.sqrt(np.maximum(di,1)).astype(np.float32)
def ev(fn):
    tops=[]
    for s in range(0,NU,3000): tops.append(topk_from_scores(fn(s,min(NU,s+3000)),X[s:s+3000]))
    return round(recall(np.vstack(tops),b),5)
for k in [128,256]:
    U_,S_,Vt=svds(Rn.astype(np.float32),k=k); V=np.ascontiguousarray(Vt.T.astype(np.float32))
    Vs=V*dsq[:,None]   # item embedding incl. degree scaling used at scoring
    print('k',k,'CF',ev(lambda s,e:(Rn[s:e]@V)@Vs.T),flush=True)
    w=np.sqrt(di+1.0).astype(np.float32)   # weight popular items more in the regression (their V is reliable)
    for lam in [100.0,1000.0]:
        Fw=F*w[:,None]; M=np.linalg.solve(Fw.T@Fw+lam*np.eye(F.shape[1],dtype=np.float32),Fw.T@(V*w[:,None]))
        Vh=F@M; Vhs=Vh*dsq[:,None]
        r2=1-((V-Vh)**2).sum()/((V-V.mean(0))**2).sum()
        print('  lam',lam,'R2',round(float(r2),3),'content-only',ev(lambda s,e:(Rn[s:e]@V)@Vhs.T),
              'blend0.5',ev(lambda s,e:(Rn[s:e]@V)@(Vs+0.5*Vhs).T),'blend1',ev(lambda s,e:(Rn[s:e]@V)@(Vs+1.0*Vhs).T),'blend2',ev(lambda s,e:(Rn[s:e]@V)@(Vs+2.0*Vhs).T),
              'both-sides',ev(lambda s,e:(Rn[s:e]@(V+Vh))@(Vs+Vhs).T),round(time.time()-t),flush=True)
