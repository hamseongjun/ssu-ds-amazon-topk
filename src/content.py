from common import *
import time
from sklearn.feature_extraction.text import TfidfVectorizer
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl'); X=mat(a); m=pd.read_pickle('meta.pkl')
def topk_sim(T,K=100):
    rows=[];cols=[];vals=[]
    for s in range(0,NI,2000):
        S=(T[s:s+2000]@T.T).toarray(); S[np.arange(S.shape[0]),np.arange(s,s+S.shape[0])]=0
        idx=np.argpartition(-S,K,axis=1)[:,:K]
        rows.append(np.repeat(np.arange(s,s+S.shape[0]),K)); cols.append(idx.ravel()); vals.append(np.take_along_axis(S,idx,1).ravel())
    return sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NI,NI))
def ev(W,bs=3000):
    tops=[]
    for s in range(0,NU,bs): tops.append(topk_from_scores((X[s:s+bs]@W).toarray(),X[s:s+bs]))
    return recall(np.vstack(tops),b)
def evmax(W,bs=1000):
    tops=[]; Wc=W.tocsc()
    for s in range(0,NU,bs):
        xb=X[s:s+bs]; S=np.zeros((xb.shape[0],NI),np.float32)
        r,c=xb.nonzero()
        # max over user's items: loop over item positions
        sub=W[c].tocoo(); np.maximum.at(S,(r[sub.row],sub.col),sub.data)
        tops.append(topk_from_scores(S,xb))
    return recall(np.vstack(tops),b)
t=time.time()
for name,txt,kw in [('title w1-2',m.title.values,dict(ngram_range=(1,2),min_df=2,sublinear_tf=True)),
                    ('title+store+cat',(m.title+' '+m.store+' '+m.cats.apply(lambda c:' '.join(c[1:]))).values,dict(ngram_range=(1,2),min_df=2,sublinear_tf=True)),
                    ('title char3-5',m.title.values,dict(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True,max_features=200000))]:
    T=TfidfVectorizer(**kw).fit_transform(txt).astype(np.float32)
    W=topk_sim(T,100); sp.save_npz('csim_%s.npz'%name.split()[0].replace('+','_'),W)
    print(name,'sum',round(ev(W),5),flush=True)
    W3=W.copy(); W3.data=W3.data**3; print(name,'sum^3',round(ev(W3),5),flush=True)
    print(name,'max',round(evmax(W),5),time.time()-t,flush=True)
st=pd.factorize(m.store)[0]; A=sp.csr_matrix((np.ones(NI,np.float32),(np.arange(NI),st)),shape=(NI,st.max()+1))
di=np.asarray(X.sum(0)).ravel()
Ws=(A@A.T).tocsr()@sp.diags(di**0.5); print('same store * pop^.5',round(ev(Ws.tocsr()),5),flush=True)
