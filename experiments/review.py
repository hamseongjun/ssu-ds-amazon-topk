# review-text profiles: item doc = other users' reviews, user doc = own reviews. LSA 256-d.
from common import *
import json, sys, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
mode=sys.argv[1]; t=time.time()
tr=load()
if mode=='val':
    rng=np.random.default_rng(0); r=rng.random(len(tr)); df=tr.assign(r=r)
    rank=df.groupby('user_id')['r'].rank(method='first'); cnt=df.groupby('user_id')['r'].transform('size')
    keep=~(rank<=np.maximum(1,np.round(cnt*0.2)).astype(int)).values
else: keep=np.ones(len(tr),bool)
a=tr[keep]
if mode=='val':
    chk=pd.read_pickle('trn.pkl'); assert len(chk)==len(a) and (chk.item_id.values==a.item_id.values).all()
txt=[]
with open('data/train_reviews.jsonl') as f:
    for k,line in enumerate(f):
        if keep[k]:
            d=json.loads(line); txt.append(((d.get('title') or '')+' '+(d.get('text') or ''))[:600])
        else: txt.append(None)
txt=[x for x in txt if x is not None]; print('parsed',len(txt),time.time()-t,flush=True)
vec=TfidfVectorizer(min_df=10,max_df=0.5,stop_words='english',sublinear_tf=True,max_features=80000,dtype=np.float32)
R=vec.fit_transform(txt); print('tfidf',R.shape,time.time()-t,flush=True)
n=len(a); Ai=sp.csr_matrix((np.ones(n,np.float32),(a.item_id.values,np.arange(n))),shape=(NI,n)); Au=sp.csr_matrix((np.ones(n,np.float32),(a.user_id.values,np.arange(n))),shape=(NU,n))
DI=normalize((Ai@R).tocsr()); DU=normalize((Au@R).tocsr())
svd=TruncatedSVD(256,random_state=0,algorithm='randomized',n_iter=4).fit(sp.vstack([DI,DU]))
RI=normalize(svd.transform(DI)).astype(np.float32); RU=normalize(svd.transform(DU)).astype(np.float32)
np.save('RI_%s.npy'%mode,RI); np.save('RU_%s.npy'%mode,RU); print('saved',time.time()-t,flush=True)
if mode=='val':
    b=pd.read_pickle('val.pkl'); X=mat(a); du=np.asarray(X.sum(1)).ravel()
    tops=[]
    for s in range(0,NU,2000): tops.append(topk_from_scores(RU[s:s+2000]@RI.T,X[s:s+2000]))
    print('user-doc x item-doc recall',round(recall(np.vstack(tops),b),5),flush=True)
    di=np.asarray(X.sum(0)).ravel(); tops=[]
    for s in range(0,NU,2000): tops.append(topk_from_scores((RU[s:s+2000]@RI.T)*(di[None,:]**0.3),X[s:s+2000]))
    print('  x pop^0.3',round(recall(np.vstack(tops),b),5),flush=True)
