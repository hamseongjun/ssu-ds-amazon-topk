from common import *
import time
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl')
X=mat(a); di=np.asarray(X.sum(0)).ravel()
DAY=86400000; T0=1150000000000
def ev(Q,W,bs=3000):
    tops=[]
    for s in range(0,NU,bs):
        tops.append(topk_from_scores((Q[s:s+bs]@W).toarray(),X[s:s+bs]))
    return recall(np.vstack(tops),b)
def run(B,wts,sess,al=0.5,be=0.2):
    bn=((a.timestamp.values-T0)//(DAY*B)).astype(np.int64)
    key=a.item_id.values.astype(np.int64)*100000+bn
    uk,tok=np.unique(key,return_inverse=True); NT=len(uk)
    n=len(a); one=np.ones(n,np.float32)
    if sess:
        sk=a.user_id.values.astype(np.int64)*100000+bn; _,sid=np.unique(sk,return_inverse=True)
        S=sp.csr_matrix((one,(sid,a.item_id.values)),shape=(sid.max()+1,NI)); Tk=sp.csr_matrix((one,(sid,tok)),shape=(sid.max()+1,NT))
        C=(Tk.T@S).tocoo()
    else:
        Xt=sp.csr_matrix((one,(a.user_id.values,tok)),shape=(NU,NT)); C=(Xt.T@X).tocoo()
    ct=np.bincount(tok,minlength=NT).astype(np.float32)
    C.data=C.data/((ct[C.row]**al)*(di[C.col]**be)); W=C.tocsr()
    # query with neighbor bins
    rows=[];cols=[];vals=[]
    for off,w in wts:
        k2=a.item_id.values.astype(np.int64)*100000+bn+off
        pos=np.searchsorted(uk,k2); pos[pos>=NT]=NT-1; ok=uk[pos]==k2
        rows.append(a.user_id.values[ok]); cols.append(pos[ok]); vals.append(np.full(ok.sum(),w,np.float32))
    Q=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NU,NT))
    return NT,ev(Q,W)
for B,wts,sess in [(30,[(0,1)],False),(30,[(-1,.5),(0,1),(1,.5)],False),(30,[(0,1)],True),(30,[(-1,.5),(0,1),(1,.5)],True),(7,[(-1,.6),(0,1),(1,.6)],True),(7,[(-2,.4),(-1,.7),(0,1),(1,.7),(2,.4)],False),(90,[(0,1)],True)]:
    t=time.time(); print(B,wts,sess,run(B,wts,sess),round(time.time()-t),flush=True)
m=pd.to_datetime(a.timestamp,unit='ms').dt.to_period('M').value_counts().sort_index(); print(m.tail(14).to_dict())
