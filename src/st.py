import pandas as pd, numpy as np, time
from sentence_transformers import SentenceTransformer
m=pd.read_pickle('meta.pkl'); t=time.time()
model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu'); model.max_seq_length=64
txt=(m.store+' '+m.title).tolist()
E=model.encode(txt,batch_size=64,normalize_embeddings=True,show_progress_bar=False).astype(np.float32)
np.save('ST.npy',E); print('done',E.shape,time.time()-t)
