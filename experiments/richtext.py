# Does richer product text (features bullets, description) improve the text-aware EASE?  (so far only title+store+categories were used)
from common import *
import json, time
from scipy.linalg import lapack
from sklearn.feature_extraction.text import TfidfVectorizer
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl'); X=mat(a); C=(X.T@X).tocoo(); m=pd.read_pickle('meta.pkl')
feat=['']*NI; desc=['']*NI
with open('data/item_meta.jsonl') as f:
    for line in f:
        d=json.loads(line); i=d['item_id']; feat[i]=' '.join(d.get('features') or [])[:1500]; desc[i]=' '.join(d.get('description') or [])[:1500]
feat=pd.Series(feat); desc=pd.Series(desc)
print('non-empty features %.3f description %.3f | mean chars %.0f / %.0f'%((feat!='').mean(),(desc!='').mean(),feat.str.len().mean(),desc.str.len().mean()),flush=True)
base=(m.title+' '+m.store+' '+m.cats.apply(lambda c:' '.join(c[1:])))
variants={'base':base,'base+features':base+' '+feat,'base+features+desc':base+' '+feat+' '+desc}
def cease(T,al,lam=500.0):
    G=np.zeros((NI,NI),dtype=np.float32,order='F'); G[C.row,C.col]=C.data
    for s in range(0,NI,1000): G[s:s+1000,:]+=al*(T[s:s+1000]@T.T).toarray()
    G[np.diag_indices(NI)]+=lam
    G,_=lapack.spotrf(G,lower=0,overwrite_a=1); G,_=lapack.spotri(G,lower=0,overwrite_c=1); d=np.diag(G).copy()
    for s in range(0,NI,1000):
        e=min(NI,s+1000); G[s:e,:s]=G[:s,s:e].T; blk=G[s:e,s:e]; blk[:]=np.triu(blk)+np.triu(blk,1).T
    G/=(-d)[None,:]; G[np.diag_indices(NI)]=0
    tops=[topk_from_scores(X[s:s+2000]@G,X[s:s+2000]) for s in range(0,NU,2000)]
    return recall(np.vstack(tops),b)
t=time.time()
for name in ['base+features','base+features+desc']:
    T=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=400000).fit_transform(variants[name].values).astype(np.float32).tocsr()
    for al in ([10.0,20.0] if name=='base+features' else [10.0]):
        print(name,'alpha',al,'cEASE recall %.5f'%cease(T,al),round(time.time()-t),flush=True)
