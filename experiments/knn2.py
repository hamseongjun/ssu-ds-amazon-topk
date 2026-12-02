from common import *
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl')
X=mat(a)
def evalW(W, bs=3000):
    tops=[]
    for s in range(0,NU,bs):
        S=(X[s:s+bs]@W).toarray()
        tops.append(topk_from_scores(S,X[s:s+bs]))
    return recall(np.vstack(tops),b)
du=np.asarray(X.sum(1)).ravel(); di=np.asarray(X.sum(0)).ravel()
Xn=sp.diags(1/np.maximum(du,1)**0.5)@X
Cn=(Xn.T@X).tocoo()
for al,be in [(0.7,0.2),(0.8,0.2),(0.8,0.1),(0.9,0.1),(0.8,0.0),(1.0,0.0),(0.6,0.2),(1.0,0.1),(1.2,0.0)]:
    W=Cn.copy(); W.data=W.data/((di[W.row]**al)*(di[W.col]**be)); W=W.tocsr(); W.setdiag(0)
    print('al',al,'be',be, round(evalW(W),5),flush=True)
# time analysis: gap between val item timestamp and nearest train timestamp of same user
ta=a.groupby('user_id')['timestamp'].apply(lambda s: np.sort(s.values))
gaps=[]
for u,t in zip(b.user_id.values[:20000], b.timestamp.values[:20000]):
    arr=ta[u]; gaps.append(np.min(np.abs(arr-t))/86400000)
gaps=np.array(gaps)
print('nearest-train gap days quantiles', np.quantile(gaps,[0.1,0.25,0.5,0.75,0.9]))
print('frac same ms', (gaps==0).mean(), 'within 1 day', (gaps<1).mean(), 'within 7d',(gaps<7).mean(), '30d',(gaps<30).mean())
