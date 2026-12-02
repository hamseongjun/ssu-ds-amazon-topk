from common import *
import sys
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl')
X=mat(a)
DAY=86400000
def build(binsize_days):
    t0=a.timestamp.min()
    bn=((a.timestamp.values-t0)//(DAY*binsize_days)).astype(int); NB=bn.max()+1
    M=sp.csr_matrix((np.ones(len(a),np.float32),(a.item_id.values,bn)),shape=(NI,NB))
    U=sp.csr_matrix((np.ones(len(a),np.float32),(a.user_id.values,bn)),shape=(NU,NB))
    return U,M,NB
def kern(NB,w,decay=None):
    offs=np.arange(-w,w+1)
    vals=np.ones(len(offs)) if decay is None else np.exp(-np.abs(offs)/decay)
    return sp.diags([np.full(NB-abs(o),v,dtype=np.float32) for o,v in zip(offs,vals)],offs,format='csr')
def ev(S_fn,bs=3000):
    tops=[]
    for s in range(0,NU,bs):
        tops.append(topk_from_scores(S_fn(s,s+bs),X[s:s+bs]))
    return recall(np.vstack(tops),b)
for bsz,w,dec in [(1,0,None),(1,1,None),(1,3,None),(7,0,None),(7,1,None),(7,4,2),(30,1,None),(30,3,1.5)]:
    U,M,NB=build(bsz)
    UK=(U@kern(NB,w,dec)).tocsr(); MT=M.T.tocsr()
    print('bin',bsz,'w',w,dec, round(ev(lambda s,e:(UK[s:e]@MT).toarray()),5),flush=True)
