# time-localized scores: score(u,j) = sum_{i in u} W[i,j] * A[j, bin(t_ui)]
from common import *
import time
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl'); X=mat(a); di=np.asarray(X.sum(0)).ravel(); du=np.asarray(X.sum(1)).ravel()
DAY=86400000; T0=1150000000000
def activity(B,w,norm):
    bn=((a.timestamp.values-T0)//(DAY*B)).astype(int); NB=bn.max()+1
    M=sp.csr_matrix((np.ones(len(a),np.float32),(a.item_id.values,bn)),shape=(NI,NB))
    offs=np.arange(-w,w+1); K=sp.diags([np.full(NB-abs(o),np.exp(-abs(o)/max(w,1)*1.5),dtype=np.float32) for o in offs],offs)
    A=np.asarray((M@K).todense(),dtype=np.float32)
    if norm=='share': A=A/(A.sum(1,keepdims=True)+3.0)*NB**0.5
    elif norm=='sqrt': A=np.sqrt(A)
    return A,bn,NB
def ev_tok(W,A,bn,mix=0.0,bs=2000):
    # tokens = each interaction; Wtok row = W[item] * A[:,bin]
    tops=[]; ui=a.user_id.values; ii=a.item_id.values
    order=np.argsort(ui,kind='stable'); ui=ui[order]; ii=ii[order]; bb=bn[order]
    ptr=np.searchsorted(ui,np.arange(0,NU+1))
    for s in range(0,NU,bs):
        e=min(NU,s+bs); lo,hi=ptr[s],ptr[e]
        Wt=W[ii[lo:hi]].tocoo()
        val=Wt.data*(A[Wt.col,bb[lo:hi][Wt.row]]+mix)
        S=sp.csr_matrix((val,(ui[lo:hi][Wt.row]-s,Wt.col)),shape=(e-s,NI)).toarray()
        tops.append(topk_from_scores(S,X[s:e]))
    return recall(np.vstack(tops),b)
Xn=sp.diags((1/np.maximum(du,1)**0.5).astype(np.float32))@X
C=(Xn.T@X).tocoo(); C.data=C.data/((di[C.row]**0.6)*(di[C.col]**0.2)); W1=C.tocsr(); W1.setdiag(0); W1.eliminate_zeros()
Wc=sp.load_npz('csim_title_store_cat.npz').tocsr(); Wc.data=Wc.data**3
Bc=sp.load_npz('ceaseB_val.npz').tocsr()
t=time.time()
for name,W in [('knn',W1),('content',Wc),('cease',Bc)]:
    A,bn,NB=activity(30,3,'share'); ones=np.ones_like(A)
    print(name,'no-time',round(ev_tok(W,ones*0+1,bn),5),flush=True)
    for B,w,norm in [(30,3,'share'),(90,2,'share'),(30,3,'sqrt')]:
        A,bn,NB=activity(B,w,norm)
        for mix in [0.0, float(A[A>0].mean())]:
            print(name,B,w,norm,'mix',round(mix,3),round(ev_tok(W,A,bn,mix),5),round(time.time()-t),flush=True)
