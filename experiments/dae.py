# Content-aware denoising autoencoder (Mult-DAE style). item emb = ID emb + linear(content features)
# usage: dae.py MODE EPOCHS [d]
from common import *
import torch, time, sys
torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(1)
mode=sys.argv[1]; EP=int(sys.argv[2]); d=int(sys.argv[3]) if len(sys.argv)>3 else 200
a=pd.read_pickle('trn.pkl') if mode=='val' else load()
X=mat(a).tocsr(); b=pd.read_pickle('val.pkl') if mode=='val' else None
def std(F): F=F-F.mean(0); return F/(F.std(0)+1e-6)
F=torch.tensor(np.hstack([std(np.load('ST.npy')),std(np.load('LSA512.npy'))]).astype(np.float32))
nf=F.shape[1]
Pid=torch.nn.Parameter(torch.randn(NI,d)*0.01); Qid=torch.nn.Parameter(torch.randn(NI,d)*0.01)
Ap=torch.nn.Linear(nf,d); Aq=torch.nn.Linear(nf,d); b1=torch.nn.Parameter(torch.zeros(d)); bo=torch.nn.Parameter(torch.zeros(NI))
for L in (Ap,Aq): torch.nn.init.normal_(L.weight,std=0.01/np.sqrt(nf)*10); torch.nn.init.zeros_(L.bias)
params=[Pid,Qid,b1,bo]+list(Ap.parameters())+list(Aq.parameters())
opt=torch.optim.Adam([{'params':[Pid,Qid],'weight_decay':0.0},{'params':[b1,bo]+list(Ap.parameters())+list(Aq.parameters()),'weight_decay':1e-5}],lr=2e-3)
fdrop=torch.nn.Dropout(0.2)
def embs(train):
    Fx=fdrop(F) if train else F
    return Pid+Ap(Fx), Qid+Aq(Fx)
def to_t(xb):
    xb=xb.tocoo(); return torch.sparse_coo_tensor(np.vstack([xb.row,xb.col]),xb.data,xb.shape).coalesce()
def evaluate():
    with torch.no_grad():
        P,Q=embs(False); tops=[]
        for s in range(0,NU,2000):
            xb=X[s:s+2000]; n=np.sqrt(np.maximum(np.asarray(xb.sum(1)).ravel(),1))
            h=torch.tanh(torch.sparse.mm(to_t(sp.diags(1/n)@xb),P)+b1); S=(h@Q.T+bo).numpy()
            tops.append(topk_from_scores(S,xb))
        return recall(np.vstack(tops),b)
BS=1024; t=time.time(); best=0
for ep in range(1,EP+1):
    perm=np.random.permutation(NU); tot=0
    for s in range(0,NU,BS):
        idx=perm[s:s+BS]; xb=X[idx]
        keep=xb.copy(); keep.data=keep.data*(np.random.rand(len(keep.data))>0.5); keep.eliminate_zeros()
        n=np.sqrt(np.maximum(np.asarray(keep.sum(1)).ravel(),1))
        P,Q=embs(True)
        h=torch.tanh(torch.sparse.mm(to_t(sp.diags(1/n)@keep),P)+b1)
        logp=torch.log_softmax(h@Q.T+bo,dim=1)
        y=to_t(xb).to_dense()
        loss=-(logp*y).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); tot+=loss.item()
    msg='ep %d loss %.3f t %.0f'%(ep,tot/(NU/BS),time.time()-t)
    if mode=='val' and (ep%4==0 or ep==EP):
        r=evaluate(); msg+=' recall %.5f'%r
    print(msg,flush=True)
    if ep%4==0 or ep==EP:
        with torch.no_grad():
            P,Q=embs(False); np.savez('dae_%s.npz'%mode,P=P.numpy(),Q=Q.numpy(),b1=b1.numpy(),bo=bo.numpy(),ep=ep)
