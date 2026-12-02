# 문장 임베딩(ST.npy) 코사인 유사도 기준 상품별 최근접 30개 -> csim_st.npz
from common import *
E=np.load('ST.npy'); rows=[];cols=[];vals=[]
for s in range(0,NI,2000):
    S=E[s:s+2000]@E.T; S[np.arange(S.shape[0]),np.arange(s,s+S.shape[0])]=0
    idx=np.argpartition(-S,30,axis=1)[:,:30]; rows.append(np.repeat(np.arange(s,s+S.shape[0]),30)); cols.append(idx.ravel()); vals.append(np.take_along_axis(S,idx,1).ravel())
sp.save_npz('csim_st.npz',sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NI,NI))); print('saved csim_st.npz')
