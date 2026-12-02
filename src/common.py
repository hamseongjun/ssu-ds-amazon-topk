import numpy as np, pandas as pd, scipy.sparse as sp
D='data/'
NU, NI = 36043, 19547
def load():
    return pd.read_csv(D+'train.csv')
def split(tr, frac=0.2, seed=0):
    rng=np.random.default_rng(seed)
    r=rng.random(len(tr))
    df=tr.assign(r=r)
    rank=df.groupby('user_id')['r'].rank(method='first')
    cnt=df.groupby('user_id')['r'].transform('size')
    nval=np.maximum(1,np.round(cnt*frac)).astype(int)
    isval=(rank<=nval).values
    return tr[~isval].reset_index(drop=True), tr[isval].reset_index(drop=True)
def mat(df, vals=None):
    v=np.ones(len(df),dtype=np.float32) if vals is None else vals.astype(np.float32)
    return sp.csr_matrix((v,(df.user_id.values,df.item_id.values)),shape=(NU,NI))
def topk_from_scores(S, Xseen_batch, k=20):
    S=np.asarray(S,dtype=np.float32)
    S[Xseen_batch.nonzero()]=-np.inf
    idx=np.argpartition(-S,k,axis=1)[:,:k]
    part=np.take_along_axis(S,idx,axis=1)
    o=np.argsort(-part,axis=1)
    return np.take_along_axis(idx,o,axis=1)
def recall(top, val):
    # top: (NU,k) array ; val: df
    gt=val.groupby('user_id')['item_id'].apply(set)
    hit=0; den=0
    for u,g in gt.items():
        hit+=len(g.intersection(top[u].tolist())); den+=min(len(g),20)
    return hit/den
