# GPU 노트북(Colab/Kaggle)에 올릴 입력 묶음: 문장 임베딩, 이미지 임베딩, 검증 분할 표시 -> bundle.npz
from common import *
tr=load(); rng=np.random.default_rng(0); r=rng.random(len(tr)); df=tr.assign(r=r)
rank=df.groupby('user_id')['r'].rank(method='first'); cnt=df.groupby('user_id')['r'].transform('size')
isval=(rank<=np.maximum(1,np.round(cnt*0.2)).astype(int)).values
chk=pd.read_pickle('trn.pkl'); a=tr[~isval]; assert len(chk)==len(a) and (chk.item_id.values==a.item_id.values).all()
np.savez_compressed('bundle.npz',ST=np.load('ST.npy').astype(np.float16),CLIP=np.load('CLIP.npy').astype(np.float16),isval=isval); print('saved bundle.npz')
