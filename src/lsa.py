# 상품명+브랜드+카테고리 TF-IDF 를 512차원으로 축소(SVD) -> LSA512.npy
from common import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
m=pd.read_pickle('meta.pkl')
txt=(m.title+' '+m.store+' '+m.cats.apply(lambda c:' '.join(c[1:]))).values
T=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True).fit_transform(txt).astype(np.float32)
np.save('LSA512.npy',TruncatedSVD(512,random_state=0,n_iter=3).fit_transform(T).astype(np.float32)); print('saved LSA512.npy')
