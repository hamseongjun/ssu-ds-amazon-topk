# clipemb.py 가 500개 단위로 저장한 이미지 임베딩 조각을 하나로 합침 -> CLIP.npy
import numpy as np
E=np.vstack([np.load('data/clip/%d.npy'%s) for s in range(0,19547,500)])
print(E.shape,(np.abs(E).sum(1)==0).sum(),'items without image'); np.save('CLIP.npy',E)
