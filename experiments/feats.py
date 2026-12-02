# usage: feats.py MODE  (val|test)  -> writes F_{mode}.npy, UI_{mode}.npy, y_val.npy
from common import *
import sys, time, os
mode=sys.argv[1]
a=pd.read_pickle('trn.pkl') if mode=='val' else load()
X=mat(a); du=np.asarray(X.sum(1)).ravel(); di=np.asarray(X.sum(0)).ravel()
DAY=86400000; T0=1150000000000
t0=time.time()
def norm_w(C,al,be):
    W=C.tocoo(copy=True); W.data=W.data/((di[W.row]**al)*(di[W.col]**be)+1e-9); W=W.tocsr(); W.setdiag(0); W.eliminate_zeros(); return W.astype(np.float32)
# 1) item KNN
Xn=sp.diags((1/np.maximum(du,1)**0.5).astype(np.float32))@X
W1=norm_w(Xn.T@X,0.6,0.2)
# 2) same-session co-occurrence (user,day) and (user,30day)
def sess_w(binsz,al,be):
    sid=a.user_id.values.astype(np.int64)*100000+((a.timestamp.values-T0)//(DAY*binsz))
    _,s=np.unique(sid,return_inverse=True)
    Xs=sp.csr_matrix((np.ones(len(a),np.float32),(s,a.item_id.values)),shape=(s.max()+1,NI))
    return norm_w(Xs.T@Xs,al,be)
Wsd=sess_w(1,0.6,0.2); Wsm=sess_w(30,0.6,0.2)
# 3) EASE (sparsified)
Bs=sp.load_npz('easeB_%s.npz'%mode).tocsr()
# 4) time popularity
def tbin(binsz):
    bn=((a.timestamp.values-T0)//(DAY*binsz)).astype(int); NB=bn.max()+1
    M=sp.csr_matrix((np.ones(len(a),np.float32),(a.item_id.values,bn)),shape=(NI,NB))
    U=sp.csr_matrix((np.ones(len(a),np.float32),(a.user_id.values,bn)),shape=(NU,NB))
    return U,M,NB
def kern(NB,w,decay=None):
    offs=np.arange(-w,w+1); vals=np.ones(len(offs)) if decay is None else np.exp(-np.abs(offs)/decay)
    return sp.diags([np.full(NB-abs(o),v,dtype=np.float32) for o,v in zip(offs,vals)],offs,format='csr')
Ud,Md,NBd=tbin(1); UKd=(Ud@kern(NBd,1)).tocsr(); MdT=Md.T.tocsr()
Uw,Mw,NBw=tbin(7); UKw=(Uw@kern(NBw,1)).tocsr(); MwT=np.ascontiguousarray(Mw.T.toarray())
Um,Mm,NBm=tbin(30); UKm=(Um@kern(NBm,3,1.5)).tocsr(); MmT=np.ascontiguousarray(Mm.T.toarray())
# 5) content
m=pd.read_pickle('meta.pkl')
store=pd.factorize(m.store)[0]; catp=pd.factorize(m.cats.apply(lambda c:'|'.join(c)))[0]
cat4=pd.factorize(m.cats.apply(lambda c:'|'.join(c[:4])))[0]; gen=pd.factorize(m.cats.apply(lambda c:c[1] if len(c)>1 else ''))[0]
def oh(ids): return sp.csr_matrix((np.ones(NI,np.float32),(np.arange(NI),ids)),shape=(NI,ids.max()+1))
US=(X@oh(store)).tocsr(); UC=(X@oh(catp)).tocsr(); UC4=(X@oh(cat4)).tocsr(); UG=(X@oh(gen)).tocsr()
if not os.path.exists('E.npy'):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    txt=(m.title+' '+m.store+' '+m.cats.apply(lambda c:' '.join(c[1:]))).values
    T=TfidfVectorizer(min_df=3,sublinear_tf=True,ngram_range=(1,2),max_features=60000).fit_transform(txt)
    E=TruncatedSVD(64,random_state=0).fit_transform(T).astype(np.float32); E/=np.linalg.norm(E,axis=1,keepdims=True)+1e-9
    np.save('E.npy',E)
E=np.load('E.npy'); UP=(sp.diags((1/np.maximum(du,1)).astype(np.float32))@X)@E; UP/=np.linalg.norm(UP,axis=1,keepdims=True)+1e-9
price=pd.to_numeric(m.price,errors='coerce').values; lp=np.log1p(np.where(np.isnan(price),np.nan,price)).astype(np.float32)
lp0=np.nan_to_num(lp,nan=0.0); has=(~np.isnan(lp)).astype(np.float32)
ulp=(X@lp0)/np.maximum(X@has,1)
ravg=a.groupby('item_id').rating.mean().reindex(range(NI)).fillna(0).values.astype(np.float32)
days=((a.timestamp.values-T0)/DAY)
imed=a.assign(d=days).groupby('item_id').d.median().reindex(range(NI)).fillna(0).values.astype(np.float32)
imin=a.assign(d=days).groupby('item_id').d.min().reindex(range(NI)).fillna(0).values.astype(np.float32)
g=a.assign(d=days).groupby('user_id').d; umed=g.median().reindex(range(NU)).fillna(0).values.astype(np.float32); umax=g.max().reindex(range(NU)).fillna(0).values.astype(np.float32); umin=g.min().reindex(range(NU)).fillna(0).values.astype(np.float32)
urat=a.groupby('user_id').rating.mean().reindex(range(NU)).fillna(0).values.astype(np.float32)
print('setup',time.time()-t0,flush=True)
NAMES=['s1','se','ssd','ssm','td','twk','tmo','sc','s1r','ser','pop','twk_r','tmo_r','st_cnt','st_fr','cat_cnt','cat4_fr','gen_fr','du','ravg','lp','lp_diff','imed_umed','imin_umax','imin_umin','uspan','urat']
def topmask(S,k,mask):
    idx=np.argpartition(-S,k,axis=1)[:,:k]; np.put_along_axis(mask,idx,True,axis=1)
FU=[];FI=[];FF=[]
bs=1000
for s in range(0,NU,bs):
    e=min(NU,s+bs); n=e-s; xb=X[s:e]; seen=xb.nonzero()
    S1=(xb@W1).toarray(); Se=(xb@Bs).toarray(); Ssd=(xb@Wsd).toarray(); Ssm=(xb@Wsm).toarray()
    Td=(UKd[s:e]@MdT).toarray(); Twk=UKw[s:e]@MwT; Tmo=UKm[s:e]@MmT
    Twk=np.asarray(Twk); Tmo=np.asarray(Tmo)
    Sc=UP[s:e]@E.T
    mask=np.zeros((n,NI),bool)
    for S,k in [(S1,100),(Se,100),(Ssd,40),(Ssm,40),(Twk,30),(Sc,30)]:
        S2=S.copy(); S2[seen]=-np.inf; topmask(S2,k,mask)
    r,c=mask.nonzero(); u=r+s
    m1=S1.max(1,keepdims=True)+1e-9; me=Se.max(1,keepdims=True)+1e-9
    USd=US[s:e].toarray(); UCd=UC[s:e].toarray(); UC4d=UC4[s:e].toarray(); UGd=UG[s:e].toarray()
    f=np.stack([S1[r,c],Se[r,c],Ssd[r,c],Ssm[r,c],Td[r,c],Twk[r,c],Tmo[r,c],Sc[r,c],(S1/m1)[r,c],(Se/me)[r,c],di[c],
        Twk[r,c]/di[c],Tmo[r,c]/di[c],USd[r,store[c]],USd[r,store[c]]/du[u],UCd[r,catp[c]],UC4d[r,cat4[c]]/du[u],UGd[r,gen[c]]/du[u],du[u],ravg[c],lp[c],lp[c]-ulp[u],
        imed[c]-umed[u],imin[c]-umax[u],imin[c]-umin[u],umax[u]-umin[u],urat[u]],1).astype(np.float32)
    FU.append(u.astype(np.int32)); FI.append(c.astype(np.int32)); FF.append(f)
    if s%5000==0: print(s,len(r)/n,time.time()-t0,flush=True)
U_=np.concatenate(FU); I_=np.concatenate(FI); F_=np.concatenate(FF)
np.save('F_%s.npy'%mode,F_); np.save('UI_%s.npy'%mode,np.stack([U_,I_]))
import json; json.dump(NAMES,open('names.json','w'))
if mode=='val':
    b=pd.read_pickle('val.pkl')
    key=set((b.user_id.values.astype(np.int64)*NI+b.item_id.values).tolist())
    y=np.isin(U_.astype(np.int64)*NI+I_, np.fromiter(key,dtype=np.int64)).astype(np.int8)
    np.save('y_val.npy',y)
    print('cand recall',y.sum()/len(b),'rows',len(y),'avg cands',len(y)/NU,flush=True)
print('done',time.time()-t0,flush=True)
